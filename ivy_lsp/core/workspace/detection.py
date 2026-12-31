"""Auto-detect the correct Ivy workspace scope.

Provides a multi-strategy detection pipeline that narrows the workspace
to the relevant subset of ``.ivy`` files, avoiding noisy doc/example
files and reducing indexing time.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any, Iterable, Iterator, List, NamedTuple, Optional

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.brought_links import brought_link_out
from ivy_lsp.infra.utils.folder_exclusion import (
    excluded_in_one_form,
    is_excluded_path,
    may_name_a_protocol,
    path_in_workspace,
    paths_in_one_form,
)
from ivy_lsp.infra.utils.shared_folder import may_be_planted

logger = get_logger(__name__)

_IVYWORKSPACE_FILENAME = ".ivyworkspace"

# What is wrong with a marker that _read_marker gives no object for.
_NOT_AN_OBJECT = "it is not a readable JSON object"
# What is wrong with a marker that _apply_marker gives no configuration for.
_NOT_SUPPORTED = "its version is not supported"


@dataclass
class WorkspaceLayer:
    """A named layer of include paths with a priority."""

    id: str
    include_paths: list[str]
    priority: int = 1
    depends_on: list[str] = field(default_factory=list)


@dataclass
class WorkspaceConfig:
    """Result of workspace detection (v3 schema).

    The ``scope_detection`` field controls how endpoint mirror scope
    partitions are computed:

    - ``"auto"`` (default): partitions are dynamically derived from the
      include graph after indexing.  No manual configuration needed.
    - ``"explicit"``: reserved for future manual partition hints.
    """

    workspace_root: str
    include_paths: list[str] = field(default_factory=list)
    # The whole workspace's (workspace_exclude_paths), whichever marker was found.
    exclude_paths: list[str] = field(default_factory=list)
    detected_by: str = "fallback"  # explicit, marker, hint, heuristic, fallback
    project_type: Optional[str] = None  # panther, standalone, None
    scope_detection: str = "auto"  # auto, explicit
    standard_library: Optional[str] = None  # e.g. "ivy/include/1.7"
    workspace_layers: list[WorkspaceLayer] = field(default_factory=list)
    workspace_groups: dict[str, list[str]] = field(default_factory=dict)
    protocol_id: Optional[str] = None
    workspace_root_offset: Optional[str] = None
    # The marker file that gave this root, a faulty one included; None for a config
    # no single marker produced (a merged heuristic config, an explicit root without
    # one).
    marker_path: Optional[str] = None
    # What is wrong with that marker when it gave the root alone, else None. The
    # layers are then missing, not absent: an index built without them would lack
    # what they include.
    marker_fault: Optional[str] = None
    # The markers of this workspace whose layers are not used here, each with the
    # reason: faulty, marker_path among them, of an unsupported version or not to be
    # merged. The layers they name can be missing for a protocol without a sound marker
    # of its own. A marker of a protocol is none of them when one in the root or above
    # it is in use: the protocols' are then not asked for layers.
    markers_passed_over: dict[str, str] = field(default_factory=dict)


class _PassedOver(NamedTuple):
    """Why a marker's layers are not used, and the roots that may lack them."""

    reason: str
    roots: tuple[str, ...]


def _read_marker(marker_path: str) -> Optional[dict]:
    """Read an ``.ivyworkspace`` file; None when it is not a readable JSON object.

    What that costs is the caller's to say: a WARNING here would name the file again
    for each reader.
    """
    try:
        with open(marker_path) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            logger.debug("Invalid .ivyworkspace (not a JSON object): %s", marker_path)
            return None
        return data
    except (OSError, ValueError, RecursionError) as exc:
        logger.debug("Failed to read .ivyworkspace at %s: %s", marker_path, exc)
        return None


def _root_of_a_marker(marker_path: str, data: dict) -> str:
    """Return the workspace root that a marker gives: its folder, or by its offset."""
    marker_dir = os.path.dirname(os.path.abspath(marker_path))
    offset = data.get("workspace_root_offset")
    if offset is None:
        return marker_dir
    if not isinstance(offset, str):
        raise TypeError(f"workspace_root_offset, {offset!r}, is not a path")
    return os.path.normpath(os.path.join(marker_dir, offset))


def _root_on_the_disk(marker_path: str, data: dict) -> str:
    """Return the root that a marker gives.

    Raises:
        ValueError: When it is no folder, and when the marker came with a repository
            and its root lies outside: every file below the root counts as one of the
            workspace, and those may be private ones of the user. The folder that
            holds the marker's ``protocol-testing/`` is a root all the same
            (:func:`_holder_of_the_protocols`).
    """
    root = _root_of_a_marker(marker_path, data)
    offset = data.get("workspace_root_offset")
    if not os.path.isdir(root):
        raise ValueError(f"workspace_root_offset, {offset!r}, leads to no folder")
    real = os.path.realpath(root)
    holder = _holder_of_the_protocols(marker_path)
    if offset is not None and (holder is None or os.path.realpath(holder) != real):
        repository = _repository_around(os.path.dirname(os.path.abspath(marker_path)))
        if repository is not None and not is_excluded_path(real, [repository]):
            raise ValueError(
                f"workspace_root_offset, {offset!r}, leads out of the repository of "
                f"the marker, {repository}"
            )
    return root


def _repository_around(folder: str) -> Optional[str]:
    """Name the repository that holds a folder, by its real path; None without one.

    It is the outer one for a submodule. A worktree and a clone made with
    ``--separate-git-dir`` have a ``.git`` file too, and nothing above them is theirs.
    """
    found = None
    while True:
        if os.path.lexists(os.path.join(folder, ".git")):
            found = os.path.realpath(folder)
            if not _is_a_submodule(folder):
                return found
        above = os.path.dirname(folder)
        if above == folder:
            return found
        folder = above


def _is_a_submodule(folder: str) -> bool:
    """Whether git keeps the data of *folder* among the submodules of a repository."""
    try:
        gitdir = _gitdir_in_the_file(folder)
    except (OSError, ValueError):
        return False
    if gitdir is None or os.path.lexists(os.path.join(gitdir, "commondir")):
        return False  # A worktree has a commondir, one of a submodule too.
    _, git, inside = gitdir.partition(f"{os.sep}.git{os.sep}")
    # A worktree keeps those of its own below ``.git/worktrees/<name>/modules/``.
    return bool(git) and "modules" in inside.split(os.sep)


def _gitdir_in_the_file(folder: str) -> Optional[str]:
    """Return the folder that a ``.git`` file in *folder* names, or None.

    Raises:
        OSError: There is no such file, or it cannot be read.
        ValueError: It is not text.
    """
    with open(os.path.join(folder, ".git"), encoding="utf-8") as f:
        content = f.read().strip()
    if not content.startswith("gitdir:"):
        return None
    return os.path.normpath(os.path.join(folder, content[len("gitdir:") :].strip()))


@functools.lru_cache(maxsize=None)
def _warn_of_a_faulty_marker(marker_path: str, fault: str) -> None:
    # Cached, so each fault is named once however many readers ask.
    logger.warning(
        "%s excludes no folder: %s. What the other markers exclude is left out",
        marker_path,
        fault,
    )


# What the warning of a faulty root marker has told already: the marker, by its real
# path, and why it excludes no folder.
_told_at_a_root: set[tuple[str, str]] = set()


@functools.lru_cache(maxsize=None)
def _warn_of_a_faulty_root_marker(
    marker_path: str, fault: str, root: str, excludes: bool
) -> None:
    # Cached, so each fault is named once however many readers ask.
    logger.warning(
        "The marker %s is faulty: %s. %s stays the workspace root, without the "
        "layers, groups and include paths of that marker%s. It is read when a server "
        "starts",
        marker_path,
        fault,
        root,
        "" if excludes else ", which excludes no folder either",
    )


@functools.lru_cache(maxsize=None)
def _warn_of_a_marker_that_no_build_reads(marker_path: str, root: str) -> None:
    # Cached, so each marker is named once however many readers ask.
    logger.warning(
        "%s gives the workspace %s, but no index build reads which folders it "
        "excludes: it stands neither in or above that root nor in the folder of a "
        "protocol there. The live readers leave those folders out, and a stored "
        "index can hold them",
        marker_path,
        root,
    )


def _exclusions_of_a_marker(
    marker_path: str, workspace_root: str
) -> tuple[tuple[str, ...], Optional[str]]:
    """Name the folders that one marker excludes, relative to *workspace_root*.

    A marker writes them from the root it gives, which for a protocol's marker without
    an offset is the protocol's folder. Only the fields that say which folders are
    looked at: a fault in the marker's layers takes no exclusion away.

    Returns:
        The folders in one form (:func:`paths_in_one_form`), and None. No folder, and
        the fault, for a marker that cannot be read, is of an unsupported version,
        gives no list of names or has an offset that leads to no folder.
    """
    data = _read_marker(marker_path)
    if data is None:
        return (), _NOT_AN_OBJECT
    written = data.get("exclude_paths", [])
    try:
        if not _is_supported(data):
            return (), _NOT_SUPPORTED
        own_root = _root_on_the_disk(marker_path, data)
        _check_names(written, "exclude_paths")
        places = paths_in_one_form(written, own_root)
        if os.path.realpath(own_root) != os.path.realpath(workspace_root):
            places = paths_in_one_form(
                [os.path.join(own_root, place) for place in places], workspace_root
            )
    except (TypeError, ValueError) as exc:
        return (), str(exc)
    return places, None


def _is_there(path: str | Path) -> bool:
    """Whether a file or folder stands there, one that may not be looked at included."""
    try:
        os.lstat(path)  # a marker that is a link to nothing is one without a text
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        pass  # it is there for all that can be said, and its reader names it
    return True


def _markers_of_the_workspace(workspace_root: str) -> list[str]:
    """Name the markers whose excluded folders are the workspace's.

    The root's: the one in it, and one above it that gives this root by its offset.
    Then each protocol's, by name. One that another user may have put there is passed
    over, as it is for the root (:func:`_passed_over_as_shared`).
    """
    root = os.path.realpath(workspace_root)
    own = os.path.join(workspace_root, _IVYWORKSPACE_FILENAME)
    markers = []
    if _is_there(own) and not _passed_over_as_shared(
        own, workspace_root, inside=_IVYWORKSPACE_FILENAME
    ):
        markers.append(own)
    for folder in Path(root).parents:
        above = os.path.join(folder, _IVYWORKSPACE_FILENAME)
        data = _read_marker(above) if os.path.isfile(above) else None
        try:
            gives = data and os.path.realpath(_root_of_a_marker(above, data)) == root
        except (TypeError, ValueError):
            continue  # its offset names no folder, so not this one
        if gives and not _passed_over_as_shared(
            above, str(folder), inside=_IVYWORKSPACE_FILENAME
        ):
            markers.append(above)
    return markers + [
        marker
        for marker in _markers_of_the_protocols(workspace_root)
        if not _is_anothers(marker)
    ]


def _is_anothers(marker_path: str) -> bool:
    """Ask whether a protocol's marker may be another user's, and warn of it then.

    The root is found by now, so it does not matter whether a folder is open to all:
    only the owners of the marker and of the folders on the way to it count.
    """
    folder = os.path.dirname(marker_path)
    planted = may_be_planted(folder, inside=_IVYWORKSPACE_FILENAME, named=True)
    if planted:
        _warn_of_a_shared_folder(marker_path)
    return planted


def _markers_of_the_protocols(workspace_root: str) -> list[str]:
    """Name each protocol's own marker, by the protocol's name."""
    protocol_testing_dir = os.path.join(workspace_root, "protocol-testing")
    return [
        os.path.join(protocol_testing_dir, protocol, _IVYWORKSPACE_FILENAME)
        for protocol in _discover_protocols(protocol_testing_dir)
    ]


def workspace_exclude_paths(workspace_root: str) -> tuple[str, ...]:
    """Name every folder that a marker of the workspace excludes.

    The one list of a workspace's excluded folders. The markers are the root's, which
    can stand above it and give it by its offset, and that of each protocol: a folder
    that any of them excludes is left out for all, and no marker takes another's
    exclusion back. The panther-ivy-plugin's ``lib/freshness.py`` mirrors it, as a hook
    cannot import the engine.

    Args:
        workspace_root: The folder that holds ``protocol-testing/``.

    Returns:
        The folders, relative to *workspace_root* and in one form
        (:func:`~ivy_lsp.infra.utils.folder_exclusion.excluded_in_one_form`), each
        once: the root's marker's first, then the protocols' by name. A faulty marker
        adds none, and one WARNING names it: that of :func:`detect_ivy_workspace` for
        a marker that it found faulty.
    """
    return _exclude_paths_of(_markers_of_the_workspace(workspace_root), workspace_root)


def _exclude_paths_of(markers: list[str], workspace_root: str) -> tuple[str, ...]:
    """Join what the *markers* exclude, each folder once; warn of a faulty one."""
    found: list[str] = []
    for marker in markers:
        places, fault = _exclusions_of_a_marker(marker, workspace_root)
        if fault and (os.path.realpath(marker), fault) not in _told_at_a_root:
            _warn_of_a_faulty_marker(marker, fault)
        found += places
    return excluded_in_one_form(dict.fromkeys(found), workspace_root)


def faulty_markers(workspace_root: str) -> tuple[str, ...]:
    """Name the markers of the workspace that exclude no folder because of a fault.

    Args:
        workspace_root: The folder that holds ``protocol-testing/``.

    Returns:
        Their paths relative to *workspace_root*, in the order that
        :func:`workspace_exclude_paths` reads them.
    """
    return tuple(
        os.path.relpath(marker, workspace_root)
        for marker in _markers_of_the_workspace(workspace_root)
        if _exclusions_of_a_marker(marker, workspace_root)[1] is not None
    )


def _group_of_a_protocol(
    marker_dir: str, layers: list[WorkspaceLayer]
) -> dict[str, list[str]]:
    """Give the workspace group of a protocol whose own marker declares none.

    It has the name of the protocol's folder and the ids of the marker's layers,
    so choosing it selects their files. Empty for a marker that is not directly
    in a folder of ``protocol-testing/``, and for one without layers: a group of
    no layers would select every file.
    """
    parent, protocol = os.path.split(marker_dir)
    if os.path.basename(parent) != "protocol-testing" or not layers:
        return {}
    return {protocol: [layer.id for layer in layers]}


def _lies_in(path: str, folder: str, root: str) -> bool:
    """Whether *path* is *folder* or below it, as written or where its links lead."""
    return is_excluded_path(
        path_in_workspace(path, root), [os.path.relpath(folder, root)]
    ) or is_excluded_path(
        os.path.realpath(os.path.join(root, path)), [os.path.realpath(folder)]
    )


def _groups_of_the_protocols(
    layers: list[WorkspaceLayer], root: str
) -> dict[str, list[str]]:
    """Give each protocol below *root* a group of the layers that lie in its folder.

    A layer lies in a folder when each of its include paths does, as it is written or
    where its links lead. One without paths, or with paths of several protocols, is in
    no group; neither is one outside the protocols that a layer here depends on. A
    protocol without a layer has no group: a group of no layers would select every
    file.
    """
    from ivy_lsp.core.workspace.context import protocol_directories

    if not layers:
        return {}

    groups = {}
    for folder in protocol_directories(root):
        inside = [
            layer.id
            for layer in layers
            if layer.include_paths
            and all(_lies_in(path, folder, root) for path in layer.include_paths)
        ]
        if inside:
            groups[os.path.basename(folder)] = inside
    return groups


def _is_supported(data: dict) -> bool:
    """Whether a marker's version is one that is read; a TypeError when it is none."""
    version = data.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, (int, float)):
        raise TypeError("version is not a number")
    return not version < 3


def _layers_of(data: dict) -> list[WorkspaceLayer]:
    """Take the layers of a marker; a KeyError or TypeError when they are faulty."""
    raw_layers = data.get("workspace_layers", [])
    if not isinstance(raw_layers, list) or not all(
        isinstance(layer, dict) for layer in raw_layers
    ):
        raise TypeError("workspace_layers is not a list of layers")
    layers = [
        WorkspaceLayer(
            id=layer["id"],
            include_paths=layer.get("include_paths", []),
            priority=layer.get("priority", 1),
            depends_on=layer.get("depends_on", []),
        )
        for layer in raw_layers
    ]
    _check_layers(layers)
    return layers


def _apply_marker(marker_path: str, data: dict) -> Optional[WorkspaceConfig]:
    """Build a WorkspaceConfig from a parsed marker file (v3 schema).

    Its ``exclude_paths`` stay empty: they are not one marker's to give
    (:func:`workspace_exclude_paths`).

    Returns ``None`` for unsupported v1/v2 markers instead of crashing. Raises a
    KeyError, TypeError or ValueError when the version, the offset or a layer is
    faulty.
    """
    marker_dir = os.path.dirname(os.path.abspath(marker_path))
    if not _is_supported(data):
        logger.warning(
            ".ivyworkspace v%d at %s is no longer supported; ignoring. "
            "Upgrade to v3 with workspace_layers.",
            data.get("version", 1),
            marker_path,
        )
        return None

    layers = _layers_of(data)

    # Flatten all layer include_paths into a single list for _find_source_files
    flat_include_paths = []
    for layer in layers:
        flat_include_paths.extend(layer.include_paths)

    # Parse new optional fields
    workspace_groups = data.get("workspace_groups") or _group_of_a_protocol(
        marker_dir, layers
    )
    protocol_id = data.get("protocol_id")

    return WorkspaceConfig(
        workspace_root=_root_of_a_marker(marker_path, data),
        include_paths=flat_include_paths or data.get("include_paths", []),
        detected_by="marker",
        project_type=data.get("project_type"),
        scope_detection=data.get("scope_detection", "auto"),
        standard_library=data.get("standard_library"),
        workspace_layers=layers,
        workspace_groups=workspace_groups,
        protocol_id=protocol_id,
        workspace_root_offset=data.get("workspace_root_offset"),
        marker_path=os.path.abspath(marker_path),
    )


def _check_names(value: Any, field_name: str) -> None:
    if not isinstance(value, list) or not all(_is_a_name(name) for name in value):
        raise TypeError(f"{field_name} is not a list of names")


def _check_layers(layers: list[WorkspaceLayer]) -> None:
    for layer in layers:
        if not _is_a_name(layer.id):
            raise TypeError(f"the id of a layer, {layer.id!r}, is not a name")
        _check_names(layer.include_paths, f"include_paths of the layer {layer.id}")
        _check_names(layer.depends_on, f"depends_on of the layer {layer.id}")


def _is_a_name(value: Any) -> bool:
    """Whether *value* is text that a path and a reply can hold."""
    if not isinstance(value, str) or "\0" in value:
        return False
    try:
        value.encode()
    except UnicodeEncodeError:  # half of a character, which JSON can write
        return False
    return True


def _read_config(marker_path: str, data: dict) -> Optional[WorkspaceConfig]:
    """Take a marker's configuration, with every field that a server uses checked.

    Returns:
        The configuration; None for a marker of an unsupported version.

    Raises:
        AttributeError, KeyError, TypeError, ValueError: For a faulty marker. The
            text says what is wrong, and a KeyError names the field that a layer
            lacks.
    """
    config = _apply_marker(marker_path, data)
    if config is None:
        return None
    _check_names(config.include_paths, "include_paths")
    if not isinstance(config.workspace_groups, dict):
        raise TypeError("workspace_groups is not a mapping of names to layers")
    for group, layer_ids in config.workspace_groups.items():
        if not _is_a_name(group):
            raise TypeError(f"the name of a group, {group!r}, is not a name")
        _check_names(layer_ids, f"the group {group}")
    if config.standard_library and not _is_a_name(config.standard_library):
        raise TypeError("standard_library is not a path")
    _root_on_the_disk(marker_path, data)
    if not config.workspace_groups:
        config.workspace_groups = _groups_of_the_protocols(
            config.workspace_layers, config.workspace_root
        )
    return config


def _fault_of(exc: Exception) -> str:
    """Say what is wrong with a marker that :func:`_read_config` raised *exc* for."""
    return f"a layer has no {exc}" if isinstance(exc, KeyError) else str(exc)


def _fault_of_another_root(config: WorkspaceConfig) -> str:
    """Say how a marker that is sound gives the root of another workspace."""
    offset = config.workspace_root_offset
    if offset is None:
        how = "without a workspace_root_offset its root is another"
    else:
        how = f"its workspace_root_offset, {offset!r}, leads to another root"
    return f"{how}, {config.workspace_root}"


def _holder_of_the_protocols(marker_path: str) -> Optional[str]:
    """Name the folder whose ``protocol-testing/`` holds the marker's folder, if any.

    That is the root of the marker's workspace, whatever repository each part is in.
    A repository that is ``protocol-testing/`` itself has none: its author chose that
    name, and ``git clone`` takes it for the folder, wherever the user made the clone.
    One that the user linked in the place of ``protocol-testing/`` has.
    """
    own = os.path.dirname(os.path.abspath(marker_path))
    protocols = os.path.dirname(own)
    if os.path.basename(protocols) != "protocol-testing":
        return None
    is_a_clone = _repository_around(own) == os.path.realpath(protocols)
    if is_a_clone and not os.path.islink(protocols):
        return None
    return os.path.dirname(protocols)


def _is_of_a_protocol(marker_path: str, root: str) -> bool:
    """Whether a marker stands in the folder of a protocol of *root*, a real path."""
    holder = _holder_of_the_protocols(marker_path)
    return holder is not None and os.path.realpath(holder) == root


def _roots_that_miss(
    marker_path: str, data: Optional[dict], otherwise: str
) -> tuple[str, ...]:
    """Name the workspaces whose layers a marker that is passed over may have given.

    The root that it gives comes first, or *otherwise* when that cannot be told. For a
    protocol's marker the folder that holds ``protocol-testing/`` follows, as a merge
    there reads it: that one is also taken for a root that cannot be told.
    """
    holder = _holder_of_the_protocols(marker_path)
    root = holder or otherwise
    if data is not None:
        with contextlib.suppress(TypeError, ValueError):
            root = _root_on_the_disk(marker_path, data)
    return (root,) if holder is None else (root, holder)


class FaultyMarker(ValueError):
    """A marker that holds a protocol's layers, or may, cannot be read for them."""


def layers_of_a_protocol(
    protocol_dir: str, config: WorkspaceConfig
) -> list[WorkspaceLayer]:
    """Read which layers the files of a protocol are found by.

    Args:
        protocol_dir: The protocol's folder.
        config: The configuration of its workspace.

    Returns:
        The layers of the protocol's own marker when it has a sound one, else the
        workspace's.

    Raises:
        FaultyMarker: When layers can be missing, without which the protocol's files
            would lack what they include. Its own marker is then faulty or of an
            unsupported version, or the detection passed over another that may have
            named them (``markers_passed_over``), which counts for each protocol
            without a sound marker of its own. A marker costs nothing when it names no
            layer, or when the workspace's layers find all the same what it names. One
            whose layers cannot be read may cost some. What it names is compared for
            every folder of the workspace, so one that costs only another protocol
            something counts for this one too.
    """
    own_marker = os.path.join(protocol_dir, _IVYWORKSPACE_FILENAME)
    data = _read_marker(own_marker)
    fault = None
    if data is not None:
        try:
            own = _apply_marker(own_marker, data)
        except (KeyError, TypeError, ValueError) as exc:
            fault = _fault_of(exc)
        else:
            if own is not None:
                return own.workspace_layers
            fault = _NOT_SUPPORTED
    elif _is_there(own_marker):
        fault = _NOT_AN_OBJECT

    # The one marker that the protocol's layers are known to come from.
    source = config.marker_path if _stands_at_the_root(config) else None
    skipped = config.markers_passed_over
    if fault is not None:
        source = own_marker
        skipped = {**skipped, own_marker: fault}
    told, verb = [], "are"
    for marker_path, reason in sorted(skipped.items()):
        named = _layers_named_by(marker_path)
        if named is not None and _find_as_much(
            config.workspace_layers, named, config.workspace_root
        ):
            continue
        what = "is faulty" if marker_path == source else "was passed over"
        told.append(f"The marker {marker_path} {what}: {reason}.")
        if named is None or marker_path != source:
            verb = "may be"
    if told:
        raise FaultyMarker(
            f"{' '.join(told)} The layers of {os.path.basename(protocol_dir)} {verb} "
            f"read from {'it' if len(told) == 1 else 'them'}"
        )
    return config.workspace_layers


def _layers_named_by(marker_path: str) -> Optional[list[WorkspaceLayer]]:
    """Take the layers that a marker which is not used names; None when none can tell.

    Before version 3 a marker had no layers and named its folders in
    ``include_paths``. What it says of the layers is then not known.
    """
    data = _read_marker(marker_path)
    if data is None:
        return None
    try:
        layers = _layers_of(data)
        if not layers and data.get("include_paths") and not _is_supported(data):
            return None
    except (KeyError, TypeError):
        return None
    return layers


def _find_as_much(
    used: list[WorkspaceLayer], named: list[WorkspaceLayer], root: str
) -> bool:
    """Whether the layers *used* find for each file all that the ones *named* find.

    A file belongs to the last layer with a path that holds it, and it finds the files
    of that layer and of those that the layer depends on, however far; where layers
    depend on each other in a circle, only of those that it names itself. The layer of
    a file changes at the folders that a layer names and nowhere else, so these are
    compared, by where their links lead. A folder that is not there holds nothing.

    The folders are compared, not the order in which they are searched: of two files
    with one name, the layers *used* can find the other one.
    """
    folders = {
        id(layer): [
            folder
            for path in layer.include_paths
            if _is_there(folder := Path(os.path.realpath(os.path.join(root, path))))
        ]
        for layer in (*used, *named)
    }
    only_direct = {id(layers): _depend_in_a_circle(layers) for layers in (used, named)}

    def found_from(folder: Path, layers: list[WorkspaceLayer]) -> set[Path]:
        holds = [layer for layer in layers if _is_below_one(folder, folders[id(layer)])]
        reached = {layer.id: layer for layer in holds[-1:]}
        queue = list(reached.values())
        while queue:
            wanted = queue.pop().depends_on
            for layer in layers:
                if layer.id in wanted and layer.id not in reached:
                    reached[layer.id] = layer
                    if not only_direct[id(layers)]:
                        queue.append(layer)
        return {path for layer in reached.values() for path in folders[id(layer)]}

    for folder in {path for paths in folders.values() for path in paths}:
        found = found_from(folder, used)
        if not all(_is_below_one(path, found) for path in found_from(folder, named)):
            return False
    return True


def _depend_in_a_circle(layers: list[WorkspaceLayer]) -> bool:
    try:
        TopologicalSorter({layer.id: layer.depends_on for layer in layers}).prepare()
    except CycleError:
        return True
    return False


def _is_below_one(path: Path, folders: Iterable[Path]) -> bool:
    """Whether one of the *folders* is *path* or holds it."""
    return any(path.is_relative_to(folder) for folder in folders)


def _stands_at_the_root(config: WorkspaceConfig) -> bool:
    """Whether the marker in use lies in the root or above it."""
    return config.marker_path is not None and Path(
        os.path.realpath(config.workspace_root)
    ).is_relative_to(os.path.realpath(os.path.dirname(config.marker_path)))


def _config_of_a_root_marker(
    marker_path: str, faults: dict[str, _PassedOver]
) -> Optional[WorkspaceConfig]:
    """Take the workspace from a marker whose place says that it is the one.

    A faulty marker still gives the root: the folder its offset leads to, or else its
    own folder. Looking past it would make another folder the root. One WARNING names
    it. A protocol's marker says that the root is the folder that holds
    ``protocol-testing/``, so when its offset cannot be used that folder is taken. What
    that folder says of itself, by its own marker or by its other protocols, holds
    then.

    Args:
        marker_path: The marker, a file.
        faults: Receives the marker, when it is faulty or of an unsupported version,
            with its fault, and so each protocol's marker that was passed over.

    Returns:
        The marker's configuration. For a faulty one, that of the folder that holds
        ``protocol-testing/``, or the root alone with its ``marker_fault``. None for a
        marker of an unsupported version, which counts as absent.
    """
    data = _read_marker(marker_path)
    roots = _roots_that_miss(
        marker_path, data, os.path.dirname(os.path.abspath(marker_path))
    )
    if data is None:
        fault = _NOT_AN_OBJECT
    else:
        try:
            config = _read_config(marker_path, data)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            fault = _fault_of(exc)
        else:
            if config is None:
                faults[marker_path] = _PassedOver(_NOT_SUPPORTED, roots)
            return config
    faults[marker_path] = _PassedOver(fault, roots)
    root, holder = roots[0], _holder_of_the_protocols(marker_path)
    unread = _exclusions_of_a_marker(marker_path, root)[1]
    if unread is not None:
        _told_at_a_root.add((os.path.realpath(marker_path), unread))
    _warn_of_a_faulty_root_marker(marker_path, fault, root, unread is None)
    config = None
    if root == holder:
        config = _walk_up_for_marker(
            holder, faults, max_depth=1
        ) or _build_panther_workspace(holder, faults)
    return config or WorkspaceConfig(root, marker_path=marker_path, marker_fault=fault)


#: The folders that the user named as workspace root, by their real paths.
_named_roots: set[str] = set()


def named_by_the_user(folder: str) -> bool:
    """Whether the user named a folder as the workspace root, or one below it.

    PANTHER holds the folder of its plugin, which is the usual root, and on a disk that
    shows every folder as open to all it is as open as that one.

    Args:
        folder: The folder.

    Returns:
        True for the folder of ``--workspace`` or ``IVY_WORKSPACE_ROOT`` and for each
        one above it, once the workspace was looked for.
    """
    real = os.path.realpath(folder)
    return any(Path(root).is_relative_to(real) for root in _named_roots)


def may_be_another_users(folder: str, below: str = "", *, inside: str) -> bool:
    """Ask :func:`~ivy_lsp.infra.utils.shared_folder.may_be_planted` of what was found.

    A folder below a root that the user named counts as in that root: the owners of
    the names from the root down to *inside* are asked.

    Args:
        folder: The folder that the search came to.
        below: Where below it the root was found; "" for *folder* itself.
        inside: What the engine would use in the root, a path from there.

    Returns:
        True when another user may have put it there.
    """
    named = named_by_the_user(folder)
    if not named:
        real = os.path.realpath(folder)
        above = [root for root in _named_roots if Path(real).is_relative_to(root)]
        if above:
            named, root = True, max(above, key=len)
            folder, below = root, os.path.join(os.path.relpath(real, root), below)
    return may_be_planted(folder, below, inside, named=named)


def _passed_over_as_shared(
    found: str, folder: str, below: str = "", *, inside: str
) -> bool:
    """Ask :func:`may_be_another_users` of *found*, and warn of it when it may be."""
    planted = may_be_another_users(folder, below, inside=inside)
    if planted:
        _warn_of_a_shared_folder(found)
    return planted


@functools.lru_cache(maxsize=None)
def _warn_of_a_shared_folder(found: str) -> None:
    # Cached, so each is named once however many readers look for the workspace.
    logger.warning(
        "%s is passed over: every user of this computer may write to its folder or to "
        "one above it, so another one may have put it there. To use a folder that "
        "others may write to, name it in IVY_WORKSPACE_ROOT or --workspace; what other "
        "users own in such a folder is still refused, with all that is below it, but "
        "for a real folder of root's",
        found,
    )


def _walk_up_for_marker(
    start_dir: str, faults: dict[str, _PassedOver], max_depth: int = 10
) -> Optional[WorkspaceConfig]:
    """Walk up from *start_dir* to the first ``.ivyworkspace``, a faulty one included.

    A marker of an unsupported version is passed over, and one in a folder that every
    user may write to (:func:`~ivy_lsp.infra.utils.shared_folder.may_be_planted`).
    *faults* is :func:`_config_of_a_root_marker`'s.
    """
    current = os.path.abspath(start_dir)
    for _ in range(max_depth):
        candidate = os.path.join(current, _IVYWORKSPACE_FILENAME)
        if _is_there(candidate) and not _passed_over_as_shared(
            candidate, current, inside=_IVYWORKSPACE_FILENAME
        ):
            config = _config_of_a_root_marker(candidate, faults)
            if config is not None:
                return config
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return None


def _walk_down_for_marker(
    start_dir: str,
    faults: dict[str, _PassedOver],
    max_depth: int = 6,
    refused: Iterable[str] = (),
    passed: Optional[List[str]] = None,
) -> Optional[WorkspaceConfig]:
    """Walk down up to *max_depth* levels looking for ``.ivyworkspace``.

    Folders are read in the order of their names, so every machine finds the
    same marker first. The markers *refused*, by their paths below *start_dir*, are
    passed over, and so is one with a field that cannot be read, with a warning.
    *faults* receives it with its fault, and one of an unsupported version. It
    receives a sound one that gives another root only from the ``protocol-testing/``
    of *start_dir* or a protocol there: elsewhere such a marker belongs to another
    workspace, which may still be read.
    *passed* receives every other marker that was met and not taken.
    """
    start = os.path.abspath(start_dir)
    protocols = os.path.join(start, "protocol-testing")
    for dirpath, dirnames, filenames in os.walk(start):
        rel = os.path.relpath(dirpath, start)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            dirnames.clear()
            continue
        marked = _IVYWORKSPACE_FILENAME in {*filenames, *dirnames}
        # Skip hidden dirs and common noise
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if marked:
            candidate = os.path.join(dirpath, _IVYWORKSPACE_FILENAME)
            if candidate in refused or _passed_over_as_shared(
                candidate,
                start,
                "" if rel == "." else rel,
                inside=_IVYWORKSPACE_FILENAME,
            ):
                continue
            data = _read_marker(candidate)
            fault = None
            try:
                if data is None:
                    raise ValueError(_NOT_AN_OBJECT)
                config = _read_config(candidate, data)
                if config is None:
                    fault = _NOT_SUPPORTED
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                logger.warning(
                    "Looking past the marker %s: it is faulty: %r", candidate, exc
                )
                fault = _fault_of(exc)
                config = None
            if fault is not None:
                # One that does not say which root it gives may have given this one.
                faults[candidate] = _PassedOver(
                    fault, _roots_that_miss(candidate, data, otherwise=start)
                )
            if config is not None:
                # Skip sub-workspace markers embedded in a larger project.
                if config.workspace_root_offset is not None:
                    resolved = os.path.realpath(config.workspace_root)
                    if resolved != os.path.realpath(start):
                        logger.debug(
                            "Skipping sub-workspace marker at %s "
                            "(resolved root %s != start %s)",
                            candidate,
                            resolved,
                            start,
                        )
                        if protocols in (dirpath, os.path.dirname(dirpath)):
                            faults[candidate] = _PassedOver(
                                _fault_of_another_root(config), (start,)
                            )
                        config = None
            if config is not None:
                return config
            if passed is not None:
                passed.append(candidate)
    return None


def _resolve_git_worktree(start_dir: str) -> Optional[str]:
    """If *start_dir* is inside a git worktree, return the main working tree root.

    Git worktrees store a **file** at ``.git`` (not a directory) containing::

        gitdir: /path/to/main-repo/.git/worktrees/<name>

    From that gitdir, reading the ``commondir`` file gives the path to the
    main ``.git`` directory, whose parent is the main working tree.
    """
    current = os.path.realpath(os.path.abspath(start_dir))
    for _ in range(10):
        git_path = os.path.join(current, ".git")
        if os.path.isfile(git_path):
            try:
                gitdir = _gitdir_in_the_file(current)
                if gitdir is None:
                    break
                commondir_file = os.path.join(gitdir, "commondir")
                if not os.path.isfile(commondir_file):
                    break
                with open(commondir_file) as f:
                    commondir = f.read().strip()
                if not os.path.isabs(commondir):
                    commondir = os.path.normpath(os.path.join(gitdir, commondir))
                main_root = os.path.dirname(commondir)
                main_root = os.path.realpath(main_root)
                if os.path.isdir(main_root) and main_root != current:
                    logger.debug(
                        "Resolved git worktree %s -> main tree %s",
                        current,
                        main_root,
                    )
                    return main_root
            except (OSError, ValueError) as exc:
                logger.debug("Failed to resolve git worktree: %s", exc)
            break
        elif os.path.isdir(git_path):
            break  # Regular repo, not a worktree
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return None


def one_name_per_folder(folders: Iterable[str]) -> list[str]:
    """Keep the one name of each protocol's folder that counts.

    A link in ``protocol-testing/`` gives a folder a second name. The folder's own
    name counts when it is among those given, else the first link by name, which is
    how the files below it are named too
    (:func:`~ivy_lsp.infra.utils.linked_folders.linked_protocol_folders`). A protocol's
    stored index lies in the folder and serves one name, so the other names are no
    protocols: one WARNING per process names each.

    Args:
        folders: Paths directly below ``protocol-testing/``, folders and links to
            folders.

    Returns:
        The paths that count, sorted. One that leads nowhere is left out.
    """
    counting: dict[tuple[int, int], str] = {}
    # Sorting by the kind keeps the order of the names within each.
    for folder in sorted(sorted(folders), key=os.path.islink):
        try:
            state = os.stat(folder)
        except OSError:
            continue  # gone since it was listed
        counts = counting.setdefault((state.st_dev, state.st_ino), folder)
        if counts != folder:
            _warn_of_a_second_name(folder, os.path.basename(counts))
    return sorted(counting.values())


@functools.lru_cache(maxsize=None)
def _warn_of_a_second_name(folder: str, counts: str) -> None:
    # Cached, so each name is told once however many readers list the protocols.
    logger.warning(
        "%s is another name for the folder of the protocol %s, so it is not counted "
        "as a protocol; its files and its stored index are those of %s",
        folder,
        counts,
        counts,
    )


@functools.lru_cache(maxsize=None)
def _warn_of_unlisted_protocols(protocol_testing_dir: str, cause: str) -> None:
    # Cached, so the folder is named once however many steps list the protocols.
    logger.warning(
        "Could not look for protocol markers in %s: %s", protocol_testing_dir, cause
    )


def _discover_protocols(protocol_testing_dir: str) -> list[str]:
    """Discover protocols by scanning for per-protocol ``.ivyworkspace`` markers.

    Returns a sorted list of protocol names (subdirectory names under
    *protocol_testing_dir*) that contain a ``.ivyworkspace`` file. A folder that
    cannot be entered counts, so that its reader names it. One that cannot be a
    protocol's by its name, such as ``build``, is left out.

    Falls back to an empty list if *protocol_testing_dir* does not exist, or
    cannot be listed (a WARNING names the cause).
    """
    protocols = []
    if not os.path.isdir(protocol_testing_dir):
        return protocols
    try:
        entries = sorted(os.listdir(protocol_testing_dir))
    except OSError as exc:
        _warn_of_unlisted_protocols(protocol_testing_dir, str(exc))
        return protocols
    for entry in entries:
        entry_path = os.path.join(protocol_testing_dir, entry)
        if may_name_a_protocol(entry) and os.path.isdir(entry_path):
            marker = os.path.join(entry_path, _IVYWORKSPACE_FILENAME)
            if _is_there(marker):
                protocols.append(entry)
    return protocols


def _build_panther_workspace(
    panther_ivy_root: str, faults: dict[str, _PassedOver]
) -> Optional[WorkspaceConfig]:
    """Build a WorkspaceConfig for a PANTHER panther_ivy root directory.

    Reads per-protocol ``.ivyworkspace`` markers and merges their
    fine-grained layer definitions into a single config. A layer that two
    protocols declare in the same words is merged once. The groups that markers
    declare come first; a protocol whose marker declares none then adds one, by
    the name of its folder, unless a declared group has that name. Protocols whose
    markers fail to parse, have a field that cannot be merged, resolve to a different
    root, or give an earlier protocol's layer ID to another layer are skipped with a
    warning, and add nothing. So is a second name of a protocol's folder
    (:func:`one_name_per_folder`). *faults* receives each marker that is skipped, by
    its path, with the reason. One that it holds already is passed over without a
    word: a warning has named it.
    """
    protocol_testing_dir = os.path.join(panther_ivy_root, "protocol-testing")
    discovered = [
        os.path.basename(folder)
        for folder in one_name_per_folder(
            os.path.join(protocol_testing_dir, protocol)
            for protocol in _discover_protocols(protocol_testing_dir)
        )
    ]

    if not discovered:
        logger.debug(
            "No per-protocol .ivyworkspace markers found under %s; "
            "no workspace detected",
            protocol_testing_dir,
        )
        return None

    panther_ivy_real = os.path.realpath(panther_ivy_root)
    roots = (panther_ivy_root,)
    merged_layers: list[WorkspaceLayer] = []
    merged_include_paths: list[str] = []
    merged_groups: dict[str, list[str]] = {}
    # Each with whether its marker names folders outside the protocol's own.
    undeclared_groups: list[tuple[bool, dict[str, list[str]]]] = []
    standard_library: Optional[str] = None
    markers_of_the_ids: dict[str, str] = {}
    any_marker_merged = False

    for protocol in discovered:
        marker_path = os.path.join(
            protocol_testing_dir, protocol, _IVYWORKSPACE_FILENAME
        )
        if marker_path in faults:
            continue
        data = _read_marker(marker_path)
        if data is None:
            logger.warning(
                "Skipping protocol %s: failed to read .ivyworkspace", protocol
            )
            faults[marker_path] = _PassedOver(_NOT_AN_OBJECT, roots)
            continue

        # Everything that the merge takes from the marker is read here, before any
        # of it is added.
        own = f"protocol-testing/{protocol}"
        try:
            config = _read_config(marker_path, data)
            if config is None:
                logger.warning(
                    "Skipping protocol %s: unsupported marker version", protocol
                )
                faults[marker_path] = _PassedOver(_NOT_SUPPORTED, roots)
                continue
            resolved_root = os.path.realpath(config.workspace_root)
            # A layer that an earlier protocol declared in the same words is one
            # layer, not a collision: it is merged once.
            new_layers = [
                layer for layer in config.workspace_layers if layer not in merged_layers
            ]
            new_ids = {layer.id for layer in new_layers}
            groups = dict(config.workspace_groups)
            borrows = any(
                path != own and not path.startswith(f"{own}/")
                for path in config.include_paths
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "Skipping protocol %s: %s is faulty: %r", protocol, marker_path, exc
            )
            faults[marker_path] = _PassedOver(_fault_of(exc), roots)
            continue

        # Verify resolved root matches panther_ivy_root
        if resolved_root != panther_ivy_real:
            logger.warning(
                "Skipping protocol %s: resolved root %s != expected %s",
                protocol,
                resolved_root,
                panther_ivy_real,
            )
            faults[marker_path] = _PassedOver(_fault_of_another_root(config), roots)
            continue

        # Check for layer ID collisions
        collisions = sorted(new_ids & markers_of_the_ids.keys())
        if collisions:
            logger.warning(
                "Skipping protocol %s: layer ID collision with already-merged "
                "layers: %s",
                protocol,
                collisions,
            )
            others = [f"{name} in {markers_of_the_ids[name]}" for name in collisions]
            faults[marker_path] = _PassedOver(
                f"the ids of its layers stand for others: {', '.join(others)}", roots
            )
            continue

        # Merge this protocol's layers
        markers_of_the_ids.update(dict.fromkeys(new_ids, marker_path))
        merged_layers.extend(new_layers)
        merged_include_paths.extend(
            [path for path in config.include_paths if path not in merged_include_paths]
        )
        if data.get("workspace_groups"):
            merged_groups.update(groups)
        else:
            undeclared_groups.append((borrows, groups))

        if standard_library is None and config.standard_library:
            standard_library = config.standard_library
        elif config.standard_library and config.standard_library != standard_library:
            logger.warning(
                "Protocol %s declares standard_library=%s, "
                "but %s was already selected; keeping first",
                protocol,
                config.standard_library,
                standard_library,
            )

        any_marker_merged = True

    if not any_marker_merged:
        logger.debug(
            "No valid v3 markers found under %s; no workspace detected",
            protocol_testing_dir,
        )
        return None

    # A test file's workspace is the first group that holds its layer. So a
    # protocol that lists folders outside its own comes after those that do not.
    for _, groups in sorted(undeclared_groups, key=lambda entry: entry[0]):
        for name, layer_ids in groups.items():
            merged_groups.setdefault(name, layer_ids)

    return WorkspaceConfig(
        workspace_root=panther_ivy_root,
        workspace_layers=merged_layers,
        include_paths=merged_include_paths,
        detected_by="heuristic+marker",
        project_type="panther",
        standard_library=standard_library,
        workspace_groups=merged_groups,
    )


def is_panther_workspace(root: str) -> bool:
    """Return whether *root* has the shape of a panther_ivy checkout.

    The shape is a ``protocol-testing/`` directory beside a ``panther_ivy.py``
    file; nothing else is checked.

    Args:
        root: Directory to test.

    Returns:
        True when both are present.
    """
    return os.path.isdir(os.path.join(root, "protocol-testing")) and os.path.isfile(
        os.path.join(root, "panther_ivy.py")
    )


# Where a PANTHER checkout holds its panther_ivy plugin directory.
_PANTHER_IVY_SUBPATH = ("panther", "plugins", "services", "testers", "panther_ivy")


def panther_ivy_dir(root: str) -> Optional[str]:
    """Return the panther_ivy directory that *root* is or holds, if any.

    Args:
        root: A workspace root: a panther_ivy checkout itself, or a PANTHER
            checkout holding one at ``panther/plugins/services/testers/panther_ivy``.

    Returns:
        *root* when :func:`is_panther_workspace` holds for it; otherwise the
        nested panther_ivy directory when it holds for that; otherwise None.
    """
    if is_panther_workspace(root):
        return root
    nested = os.path.join(root, *_PANTHER_IVY_SUBPATH)
    if is_panther_workspace(nested):
        return nested
    return None


def _panther_heuristic(
    start_dir: str, faults: dict[str, _PassedOver]
) -> Optional[WorkspaceConfig]:
    """Detect PANTHER project by looking for ``protocol-testing/`` with ``.ivy`` files.

    Protocols are discovered dynamically via per-protocol ``.ivyworkspace``
    markers under ``protocol-testing/`` using :func:`_discover_protocols`.
    Returns ``None`` when no markers are found. *faults* is
    :func:`_build_panther_workspace`'s.

    Algorithm mirrors ``hook_utils.get_workspace_root()`` in the
    panther-ivy-plugin hooks — keep in sync when modifying.
    """
    current = os.path.abspath(start_dir)
    for _ in range(10):
        below = os.path.join(*_PANTHER_IVY_SUBPATH)
        candidate = os.path.join(current, below)
        if (
            os.path.isdir(os.path.join(candidate, "protocol-testing"))
            and not _passed_over_as_shared(
                candidate, current, below, inside="protocol-testing"
            )
            and not _brought_from_elsewhere(current, below)
        ):
            return _build_panther_workspace(candidate, faults)
        # Maybe CWD is inside panther_ivy
        if is_panther_workspace(current) and not _passed_over_as_shared(
            current, current, inside="protocol-testing"
        ):
            return _build_panther_workspace(current, faults)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return None


def _brought_from_elsewhere(folder: str, below: str) -> bool:
    """Whether the repository has a link of its own lead out to a root; warns of it."""
    found = brought_link_out(folder, below)
    if found is None:
        return False
    logger.warning("%s, %s, gives no workspace: it leads out of %s", *found, folder)
    return True


def _gives_the_root(marker_path: str, root: str) -> bool:
    """Whether a protocol's marker can be used and gives *root*; logs nothing."""
    data = _read_marker(marker_path)
    try:
        return (
            data is not None
            and _is_supported(data)
            and (config := _read_config(marker_path, data)) is not None
            and os.path.realpath(config.workspace_root) == os.path.realpath(root)
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _is_refused_checkout(folder: str) -> bool:
    """Whether *folder* has protocols' markers and none that gives it as root.

    A ``protocol-testing/`` that cannot be listed counts as refused: it is there, and
    none of its markers can be used.
    """
    try:
        os.listdir(os.path.join(folder, "protocol-testing"))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    markers = _markers_of_the_protocols(folder)
    return bool(markers) and not any(
        _gives_the_root(marker, folder) for marker in markers
    )


def _checkouts_around(
    start_dir: str, main_tree: str, passed: Iterable[str]
) -> Iterator[str]:
    """Name the folders whose protocols a start could mean.

    Those that the start lies in, or holds where PANTHER has its panther_ivy, as
    :func:`_panther_heuristic` looks for them, but ``panther_ivy.py`` is not asked
    for. The main tree, which can lie around its worktree, is none of them. Then those
    of the protocols' markers *passed* by the walk down, unless the main tree is a
    PANTHER checkout: its worktree means the panther_ivy in that place and no other
    folder that happens to hold protocols, such as a test's.
    """
    for folder in [start_dir, *map(str, Path(start_dir).parents)][:10]:
        if folder == main_tree:
            break
        yield os.path.join(folder, *_PANTHER_IVY_SUBPATH)
        yield folder
    if os.path.isdir(
        os.path.join(main_tree, *_PANTHER_IVY_SUBPATH, "protocol-testing")
    ):
        return
    for marker in passed:
        holder = _holder_of_the_protocols(marker)
        if holder is not None:
            yield holder


def detect_ivy_workspace(
    start_dir: str,
    explicit_workspace: Optional[str] = None,
    explicit_include_paths: Optional[List[str]] = None,
    explicit_exclude_paths: Optional[List[str]] = None,
) -> WorkspaceConfig:
    """Detect the correct Ivy workspace scope.

    Whichever marker says where the workspace is, its excluded folders are those that
    any marker of the workspace excludes (:func:`workspace_exclude_paths`). A marker
    that gives the root from a place where that function does not look adds its own; an
    index build does not read them, which one WARNING says.

    A faulty marker costs its own layers and groups, and ends no detection. Where the
    marker's place says that it gives the root, in steps 1 to 3 and at the top of the
    main tree in step 5.5, the root stays, one WARNING names the file, and no step
    after it is taken. A protocol's marker whose offset cannot be used gives the folder
    that holds ``protocol-testing/``, with that folder's own marker or its other
    protocols.

    Detection priority:
        1. Explicit ``--workspace`` / ``IVY_WORKSPACE_ROOT`` env var
        2. ``IVY_LSP_WORKSPACE_HINT`` env var → check for marker or PANTHER heuristic
        3. Walk up from *start_dir* looking for ``.ivyworkspace``
        3.5. *start_dir* is itself a panther_ivy checkout: its protocols, merged
        4. Walk down 6 levels looking for ``.ivyworkspace``, past the markers that
           the merge refused. When it refused them all and no other is found, the
           answer is step 6's: such a checkout is not left for another
        5. PANTHER heuristic (``protocol-testing/`` directory)
        5.5. Git worktree resolution → re-run detection on main working tree, unless
           the start is, lies in or holds a folder with ``protocol-testing/`` that
           cannot be listed or whose protocols' markers were all refused: then step 6.
           In a worktree of PANTHER, one that the start only holds counts when it is
           PANTHER's panther_ivy
        6. Fallback: use *start_dir* as-is

    Args:
        start_dir: Starting directory (typically CWD or --workspace value).
        explicit_workspace: Value from ``--workspace`` CLI flag.
        explicit_include_paths: Pre-set include paths (from env or CLI).
        explicit_exclude_paths: Pre-set exclude paths (from env or CLI). They stand
            in place of the markers'.

    Returns:
        A WorkspaceConfig with the detected workspace root and paths.
    """
    faults: dict[str, _PassedOver] = {}
    config = _find_workspace(
        start_dir, explicit_workspace, explicit_include_paths, faults
    )
    root = os.path.realpath(config.workspace_root)
    one_for_all = _stands_at_the_root(config)
    config.markers_passed_over = {
        marker: passed.reason
        for marker, passed in faults.items()
        if root in map(os.path.realpath, passed.roots)
        and not (one_for_all and _is_of_a_protocol(marker, root))
    }
    if explicit_exclude_paths:
        config.exclude_paths = explicit_exclude_paths
        return config
    markers = _markers_of_the_workspace(config.workspace_root)
    if config.marker_path is not None:
        folder = os.path.realpath(os.path.dirname(config.marker_path))
        if folder not in {os.path.realpath(os.path.dirname(path)) for path in markers}:
            _warn_of_a_marker_that_no_build_reads(
                config.marker_path, config.workspace_root
            )
            markers.append(config.marker_path)
    config.exclude_paths = list(_exclude_paths_of(markers, config.workspace_root))
    return config


def _find_workspace(
    start_dir: str,
    explicit_workspace: Optional[str],
    explicit_include_paths: Optional[List[str]],
    faults: dict[str, _PassedOver],
) -> WorkspaceConfig:
    """Take the steps of :func:`detect_ivy_workspace` up to the excluded folders.

    *faults* receives each marker that was read and passed over, with the reason.
    """
    # 1. Explicit workspace
    ws = explicit_workspace or get_config().workspace_root
    if ws:
        ws = os.path.realpath(os.path.abspath(ws))
        logger.info("Using explicit workspace: %s", ws)
        # Still honour .ivyworkspace marker if present at the explicit root
        marker_path = os.path.join(ws, _IVYWORKSPACE_FILENAME)
        logger.debug(
            "Checking explicit workspace marker: %s (exists=%s)",
            marker_path,
            _is_there(marker_path),
        )
        _named_roots.add(ws)
        if _is_there(marker_path) and not _passed_over_as_shared(
            marker_path, ws, inside=_IVYWORKSPACE_FILENAME
        ):
            config = _config_of_a_root_marker(marker_path, faults)
            if config is not None:
                config.detected_by = (
                    "explicit" if config.marker_fault else "explicit+marker"
                )
                # Explicit CLI paths take precedence over marker
                if explicit_include_paths:
                    config.include_paths = explicit_include_paths
                return config
        return WorkspaceConfig(
            workspace_root=ws,
            include_paths=explicit_include_paths or [],
            detected_by="explicit",
        )

    abs_start = os.path.realpath(os.path.abspath(start_dir))

    # 2. Workspace hint env var
    hint = get_config().workspace_hint
    if hint:
        hint_path = os.path.join(abs_start, hint) if not os.path.isabs(hint) else hint
        marker_path = os.path.join(hint_path, _IVYWORKSPACE_FILENAME)
        if _is_there(marker_path):
            config = None
            if not _passed_over_as_shared(
                marker_path, hint_path, inside=_IVYWORKSPACE_FILENAME
            ):
                config = _config_of_a_root_marker(marker_path, faults)
            if config is not None:
                config.detected_by = "hint"
                logger.info("Workspace detected via hint: %s", config.workspace_root)
                return config
        elif os.path.isdir(hint_path):
            config = _panther_heuristic(hint_path, faults)
            if config is not None:
                config.detected_by = "hint"
                logger.info(
                    "Workspace detected via hint heuristic: %s",
                    config.workspace_root,
                )
                return config
        logger.debug("Workspace hint %s did not resolve to a workspace", hint)

    # 3. Walk up for .ivyworkspace
    config = _walk_up_for_marker(abs_start, faults)
    if config is not None:
        logger.info("Workspace detected via walk-up marker: %s", config.workspace_root)
        return config

    # 3.5. The start is itself a checkout: its protocols, merged as step 5 does.
    # The walk down would stop at the first protocol's marker.
    refused: list[str] = []
    if is_panther_workspace(abs_start) and not _passed_over_as_shared(
        abs_start, abs_start, inside="protocol-testing"
    ):
        config = _build_panther_workspace(abs_start, faults)
        if config is not None:
            logger.info(
                "Workspace detected at a panther_ivy checkout: %s",
                config.workspace_root,
            )
            return config
        # The merge took none of them, and has said why.
        refused = _markers_of_the_protocols(abs_start)

    # 4. Walk down for .ivyworkspace
    passed: list[str] = []
    config = _walk_down_for_marker(abs_start, faults, refused=refused, passed=passed)
    if config is not None:
        logger.info(
            "Workspace detected via walk-down marker: %s", config.workspace_root
        )
        return config

    # A checkout whose markers were all refused is not left: the steps below would
    # merge it again, or answer with another checkout's files.
    if refused:
        logger.info(
            "Every protocol marker was refused, using start directory: %s", abs_start
        )
        return WorkspaceConfig(workspace_root=abs_start, detected_by="fallback")

    # 5. PANTHER heuristic
    config = _panther_heuristic(abs_start, faults)
    if config is not None:
        logger.info(
            "Workspace detected via PANTHER heuristic: %s", config.workspace_root
        )
        return config

    # 5.5. Git worktree resolution: try the main working tree, but not for a checkout
    # whose markers were all refused: its files are not the main tree's.
    main_tree = _resolve_git_worktree(abs_start)
    if main_tree is not None and any(
        _is_refused_checkout(folder)
        for folder in _checkouts_around(abs_start, main_tree, passed)
    ):
        logger.info(
            "Every protocol marker of a checkout here was refused or is out of reach, "
            "so the main tree %s is not read",
            main_tree,
        )
        main_tree = None
    if main_tree is not None:
        # The main tree's own marker answers first. A marker above it is not read. A
        # main tree that is itself a checkout answers else with its protocols,
        # merged: the walk down would stop at the first protocol. It passes over what
        # was read before it, so that no warning is given twice.
        config = _walk_up_for_marker(main_tree, faults, max_depth=1)
        refused = [os.path.join(main_tree, _IVYWORKSPACE_FILENAME)]
        if (
            config is None
            and is_panther_workspace(main_tree)
            and not _passed_over_as_shared(
                main_tree, main_tree, inside="protocol-testing"
            )
        ):
            config = _build_panther_workspace(main_tree, faults)
            refused += _markers_of_the_protocols(main_tree)
        if config is None:
            config = _walk_down_for_marker(main_tree, faults, refused=refused)
        if config is None:
            config = _panther_heuristic(main_tree, faults)
        if config is not None:
            config.detected_by = f"worktree+{config.detected_by}"
            logger.info(
                "Workspace detected via worktree -> %s: %s",
                config.detected_by,
                config.workspace_root,
            )
            return config

    # 6. Fallback
    logger.info("No usable workspace marker, using start directory: %s", abs_start)
    return WorkspaceConfig(
        workspace_root=abs_start,
        detected_by="fallback",
    )
