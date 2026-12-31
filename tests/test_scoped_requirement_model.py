"""Tests for ScopedRequirementModel scoped queries."""

import pytest

from ivy_lsp.core.analysis.requirement_graph import (
    EdgeType,
    RequirementGraph,
    RequirementNode,
    StateVarNode,
    StateWrite,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from tests.helpers.save_targets import scope as _scope


def _make_req(
    file, line, kind="require", formula="true", action="", mixin_kind="before"
):
    return RequirementNode(
        id=f"{file}:{line}",
        kind=kind,
        formula_text=formula,
        line=line,
        start_col=0,
        file=file,
        monitor_action=action,
        mixin_kind=mixin_kind,
    )


@pytest.fixture
def scoped_model():
    """Model with two test scopes sharing some files.

    Test A (client test): exports quic.send, includes file_a + shared
    Test B (server test): exports quic.recv, includes file_b + shared
    Shared file has requirements on both quic.send and quic.recv.
    """
    model = ScopedRequirementModel()

    req_a1 = _make_req("/test/file_a.ivy", 10, "require", "x > 0", "quic.send")
    model.add_requirement(req_a1)
    model.add_edge(req_a1.id, EdgeType.CONSTRAINS, "quic.send")

    req_b1 = _make_req("/test/file_b.ivy", 10, "require", "y > 0", "quic.recv")
    model.add_requirement(req_b1)
    model.add_edge(req_b1.id, EdgeType.CONSTRAINS, "quic.recv")

    req_s1 = _make_req("/test/shared.ivy", 5, "require", "connected", "quic.send")
    req_s2 = _make_req("/test/shared.ivy", 10, "ensure", "acked", "quic.recv")
    model.add_requirement(req_s1)
    model.add_requirement(req_s2)
    model.add_edge(req_s1.id, EdgeType.CONSTRAINS, "quic.send")
    model.add_edge(req_s2.id, EdgeType.CONSTRAINS, "quic.recv")

    scope_a = TestScope(
        test_file="/test/test_a.ivy",
        include_closure=frozenset(
            {"/test/test_a.ivy", "/test/file_a.ivy", "/test/shared.ivy"}
        ),
        exported_actions=frozenset({"quic.send"}),
        imported_actions=frozenset(),
        tester_role="client",
        kind="entry_point",
    )
    scope_b = TestScope(
        test_file="/test/test_b.ivy",
        include_closure=frozenset(
            {"/test/test_b.ivy", "/test/file_b.ivy", "/test/shared.ivy"}
        ),
        exported_actions=frozenset({"quic.recv"}),
        imported_actions=frozenset(),
        tester_role="server",
        kind="entry_point",
    )
    model.register_test_scope(scope_a)
    model.register_test_scope(scope_b)
    return model


class TestBackwardCompatibility:
    def test_is_subclass(self):
        assert issubclass(ScopedRequirementModel, RequirementGraph)

    def test_unscoped_get_requirements_for_action(self, scoped_model):
        reqs = scoped_model.get_requirements_for_action("quic.send")
        assert len(reqs) == 2

    def test_unscoped_counts(self, scoped_model):
        counts = scoped_model.get_requirement_counts_for_action("quic.send")
        assert counts["require"] == 2


class TestScopedQueries:
    def test_scoped_requirements_test_a(self, scoped_model):
        reqs = scoped_model.get_scoped_requirements("/test/test_a.ivy")
        assert len(reqs) == 2
        ids = {r.id for r in reqs}
        assert "/test/file_a.ivy:10" in ids
        assert "/test/shared.ivy:5" in ids

    def test_scoped_requirements_test_b(self, scoped_model):
        reqs = scoped_model.get_scoped_requirements("/test/test_b.ivy")
        assert len(reqs) == 2
        ids = {r.id for r in reqs}
        assert "/test/file_b.ivy:10" in ids
        assert "/test/shared.ivy:10" in ids

    def test_scoped_counts(self, scoped_model):
        counts = scoped_model.get_scoped_counts("/test/test_a.ivy", "quic.send")
        assert counts == {"require": 2}

    def test_scoped_counts_excludes_other_test(self, scoped_model):
        counts = scoped_model.get_scoped_counts("/test/test_a.ivy", "quic.recv")
        assert counts == {}

    def test_get_tests_for_file(self, scoped_model):
        tests = scoped_model.get_tests_for_file("/test/shared.ivy")
        assert tests == {"/test/test_a.ivy", "/test/test_b.ivy"}

    def test_get_tests_for_exclusive_file(self, scoped_model):
        tests = scoped_model.get_tests_for_file("/test/file_a.ivy")
        assert tests == {"/test/test_a.ivy"}

    def test_get_tests_for_unknown_file(self, scoped_model):
        tests = scoped_model.get_tests_for_file("/unknown.ivy")
        assert tests == set()


class TestActiveTestSelector:
    def test_no_active_test_by_default(self, scoped_model):
        assert scoped_model.get_active_scope() is None

    def test_set_active_test(self, scoped_model):
        scoped_model.set_active_test("/test/test_a.ivy")
        scope = scoped_model.get_active_scope()
        assert scope is not None
        assert scope.test_file == "/test/test_a.ivy"

    def test_clear_active_test(self, scoped_model):
        scoped_model.set_active_test("/test/test_a.ivy")
        scoped_model.set_active_test(None)
        assert scoped_model.get_active_scope() is None

    def test_set_unknown_test_is_noop(self, scoped_model):
        scoped_model.set_active_test("/nonexistent.ivy")
        assert scoped_model.get_active_scope() is None


class TestCacheInvalidation:
    def test_invalidate_file_clears_scope_cache(self, scoped_model):
        scoped_model.get_scoped_requirements("/test/test_a.ivy")
        assert ("/test/test_a.ivy", False) in scoped_model._scope_cache
        scoped_model.invalidate_file("/test/shared.ivy")
        assert ("/test/test_a.ivy", False) not in scoped_model._scope_cache

    def test_invalidate_unrelated_file_preserves_cache(self, scoped_model):
        scoped_model.get_scoped_requirements("/test/test_a.ivy")
        scoped_model.invalidate_file("/test/file_b.ivy")
        assert ("/test/test_a.ivy", False) in scoped_model._scope_cache


class TestScopedNctCounts:
    """Tests for get_scoped_nct_counts() method.

    Uses per-requirement NCT classification via classify_requirement().
    Default _make_req creates mixin_kind="before", so:
      require + before = ASSUMPTION
      ensure  + before = GUARANTEE  (kind in ensure/assert)
      require + after  = GUARANTEE  (mixin_kind after)
    """

    def test_exported_action_require_before_is_assumption(self, scoped_model):
        """Require + before mixin on exported action -> ASSUMPTION."""
        entries = scoped_model.get_scoped_nct_counts("/test/test_a.ivy", "quic.send")
        assert len(entries) == 1
        assert entries[0] == {"kind": "require", "count": 2, "nct_tag": "ASSUMPTION"}

    def test_imported_action_tagged_assumption(self):
        """Requirements on imported actions are tagged ASSUMPTION."""
        model = ScopedRequirementModel()
        req = _make_req("/f.ivy", 10, "require", "x > 0", "tls.handshake")
        model.add_requirement(req)
        model.add_edge(req.id, EdgeType.CONSTRAINS, "tls.handshake")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset({"tls.handshake"}),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "tls.handshake")
        assert len(entries) == 1
        assert entries[0]["nct_tag"] == "ASSUMPTION"
        assert entries[0]["kind"] == "require"
        assert entries[0]["count"] == 1

    def test_internal_action_excluded(self):
        """Internal actions (neither exported nor imported) return empty list."""
        model = ScopedRequirementModel()
        req = _make_req("/f.ivy", 10, "require", "x > 0", "internal.helper")
        model.add_requirement(req)
        model.add_edge(req.id, EdgeType.CONSTRAINS, "internal.helper")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "internal.helper")
        assert entries == []

    def test_multiple_kinds_same_action(self):
        """Exported action with require+before and ensure+before: one NCT tag each.

        Per-requirement NCT tags: require+before=ASSUMPTION, ensure+before=GUARANTEE.
        """
        model = ScopedRequirementModel()
        req1 = _make_req("/f.ivy", 10, "require", "x > 0", "quic.send")
        req2 = _make_req("/f.ivy", 20, "ensure", "y > 0", "quic.send")
        model.add_requirement(req1)
        model.add_requirement(req2)
        model.add_edge(req1.id, EdgeType.CONSTRAINS, "quic.send")
        model.add_edge(req2.id, EdgeType.CONSTRAINS, "quic.send")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "quic.send")
        by_kind = {e["kind"]: e for e in entries}
        assert "require" in by_kind
        assert "ensure" in by_kind
        assert by_kind["require"]["nct_tag"] == "ASSUMPTION"
        assert by_kind["ensure"]["nct_tag"] == "GUARANTEE"
        assert by_kind["require"]["count"] == 1
        assert by_kind["ensure"]["count"] == 1

    def test_after_mixin_require_is_guarantee(self):
        """Require + after mixin on exported action -> GUARANTEE."""
        model = ScopedRequirementModel()
        req = _make_req(
            "/f.ivy", 10, "require", "x > 0", "quic.send", mixin_kind="after"
        )
        model.add_requirement(req)
        model.add_edge(req.id, EdgeType.CONSTRAINS, "quic.send")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "quic.send")
        assert len(entries) == 1
        assert entries[0] == {"kind": "require", "count": 1, "nct_tag": "GUARANTEE"}

    def test_mixed_mixin_kinds_produce_different_nct_tags(self):
        """Same kind (require) with different mixin_kinds gets split entries."""
        model = ScopedRequirementModel()
        req1 = _make_req(
            "/f.ivy", 10, "require", "pre > 0", "quic.send", mixin_kind="before"
        )
        req2 = _make_req(
            "/f.ivy", 20, "require", "post > 0", "quic.send", mixin_kind="after"
        )
        model.add_requirement(req1)
        model.add_requirement(req2)
        model.add_edge(req1.id, EdgeType.CONSTRAINS, "quic.send")
        model.add_edge(req2.id, EdgeType.CONSTRAINS, "quic.send")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "quic.send")
        by_tag = {e["nct_tag"]: e for e in entries}
        assert "ASSUMPTION" in by_tag
        assert "GUARANTEE" in by_tag
        assert by_tag["ASSUMPTION"]["kind"] == "require"
        assert by_tag["GUARANTEE"]["kind"] == "require"

    def test_unknown_test_returns_empty(self, scoped_model):
        """Unregistered test file returns empty list."""
        entries = scoped_model.get_scoped_nct_counts("/nonexistent.ivy", "quic.send")
        assert entries == []

    def test_unknown_action_returns_empty(self, scoped_model):
        """Action not in scope (internal) returns empty list."""
        entries = scoped_model.get_scoped_nct_counts(
            "/test/test_a.ivy", "nonexistent.action"
        )
        assert entries == []

    def test_imported_action_outside_include_closure_excluded(self):
        """Imported action requirements in files outside include_closure are dropped."""
        model = ScopedRequirementModel()
        req = _make_req("/outside.ivy", 10, "require", "x > 0", "tls.handshake")
        model.add_requirement(req)
        model.add_edge(req.id, EdgeType.CONSTRAINS, "tls.handshake")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset({"tls.handshake"}),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "tls.handshake")
        assert entries == []

    def test_entries_have_required_keys(self, scoped_model):
        """Each entry dict has kind, count, nct_tag with correct types."""
        entries = scoped_model.get_scoped_nct_counts("/test/test_a.ivy", "quic.send")
        for entry in entries:
            assert "kind" in entry
            assert "count" in entry
            assert "nct_tag" in entry
            assert isinstance(entry["count"], int)
            assert entry["count"] > 0

    def test_entries_sorted_by_kind_and_nct_tag(self):
        """Returned entries are sorted by (kind, nct_tag)."""
        model = ScopedRequirementModel()
        req1 = _make_req("/f.ivy", 10, "require", "x > 0", "quic.send")
        req2 = _make_req("/f.ivy", 20, "ensure", "y > 0", "quic.send")
        model.add_requirement(req1)
        model.add_requirement(req2)
        model.add_edge(req1.id, EdgeType.CONSTRAINS, "quic.send")
        model.add_edge(req2.id, EdgeType.CONSTRAINS, "quic.send")

        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset({"/test.ivy", "/f.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        entries = model.get_scoped_nct_counts("/test.ivy", "quic.send")
        keys = [(e["kind"], e["nct_tag"]) for e in entries]
        assert keys == sorted(keys)


class TestScopeCacheThreadSafety:
    """H5: _scope_cache must be accessed under lock."""

    def test_cache_invalidated_after_add_requirement(self):
        model = ScopedRequirementModel()
        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset(["/test.ivy", "/a.ivy"]),
            exported_actions=frozenset(["act"]),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        r1 = _make_req("/a.ivy", 1, kind="require", formula="true", action="act")
        model.add_requirement(r1)
        result1 = model.get_scoped_requirements("/test.ivy")
        assert len(result1) == 1

        # Add another requirement -- cache must be invalidated
        r2 = _make_req("/a.ivy", 2, kind="ensure", formula="true", action="act")
        model.add_requirement(r2)
        result2 = model.get_scoped_requirements("/test.ivy")
        assert len(result2) == 2, "Cache must be invalidated after add_requirement"

    def test_concurrent_read_invalidate_no_crash(self):
        import threading
        import time as time_mod

        model = ScopedRequirementModel()
        scope = TestScope(
            test_file="/test.ivy",
            include_closure=frozenset(["/test.ivy", "/a.ivy"]),
            exported_actions=frozenset(["act1"]),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        model.register_test_scope(scope)

        for i in range(50):
            model.add_requirement(
                _make_req(
                    "/a.ivy",
                    i,
                    kind="require",
                    formula="true",
                    action="act1",
                )
            )

        errors = []
        stop = threading.Event()

        def reader():
            while not stop.is_set():
                try:
                    model.get_scoped_requirements("/test.ivy")
                except Exception as e:
                    errors.append(e)

        def invalidator():
            while not stop.is_set():
                try:
                    model.invalidate_file("/a.ivy")
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(3)]
        threads += [threading.Thread(target=invalidator) for _ in range(2)]
        for t in threads:
            t.start()

        time_mod.sleep(0.5)
        stop.set()
        for t in threads:
            t.join(timeout=5)

        assert not errors, f"Thread safety errors: {errors}"


_ENTRY_A = "/p/quic_tests/a_test.ivy"
_ENTRY_B = "/p/quic_tests/b_test.ivy"
_HARNESS = "/p/stack/verify.ivy"
_SHARED = "/p/stack/shared.ivy"


@pytest.fixture
def kinded_model():
    """Two test entry points and one verification harness.

    Entry point B includes the harness; all three include the shared file.
    """
    model = ScopedRequirementModel()
    model.register_test_scope(_scope(_ENTRY_B, {_SHARED, _HARNESS}, "entry_point"))
    model.register_test_scope(_scope(_HARNESS, {_SHARED}, "harness"))
    model.register_test_scope(_scope(_ENTRY_A, {_SHARED}, "entry_point"))
    return model


class TestTestEntryPoints:
    def test_entry_point_is_a_test_entry_point(self, kinded_model):
        assert kinded_model.is_test_entry_point(_ENTRY_A)

    def test_harness_is_not_a_test_entry_point(self, kinded_model):
        assert not kinded_model.is_test_entry_point(_HARNESS)

    def test_file_without_a_scope_is_not_a_test_entry_point(self, kinded_model):
        assert not kinded_model.is_test_entry_point(_SHARED)

    def test_list_holds_only_entry_points_sorted_by_path(self, kinded_model):
        assert kinded_model.list_test_entry_points() == [_ENTRY_A, _ENTRY_B]


class TestEnclosingScopeOfKind:
    def test_first_by_path_without_an_active_scope(self, kinded_model):
        scope = kinded_model.enclosing_scope_of_kind(_SHARED, "entry_point")
        assert scope.test_file == _ENTRY_A

    def test_active_scope_of_that_kind_is_preferred(self, kinded_model):
        kinded_model.set_active_test(_ENTRY_B)
        scope = kinded_model.enclosing_scope_of_kind(_SHARED, "entry_point")
        assert scope.test_file == _ENTRY_B

    def test_active_scope_of_another_kind_is_passed_over(self, kinded_model):
        kinded_model.set_active_test(_HARNESS)
        scope = kinded_model.enclosing_scope_of_kind(_SHARED, "entry_point")
        assert scope.test_file == _ENTRY_A

    def test_active_scope_not_holding_the_file_is_passed_over(self, kinded_model):
        kinded_model.set_active_test(_ENTRY_A)
        scope = kinded_model.enclosing_scope_of_kind(_HARNESS, "entry_point")
        assert scope.test_file == _ENTRY_B

    def test_harness_kind(self, kinded_model):
        scope = kinded_model.enclosing_scope_of_kind(_SHARED, "harness")
        assert scope.test_file == _HARNESS

    def test_file_own_scope_is_excluded(self, kinded_model):
        assert kinded_model.enclosing_scope_of_kind(_HARNESS, "harness") is None
        assert kinded_model.enclosing_scope_of_kind(_ENTRY_A, "entry_point") is None

    def test_file_in_no_scope(self, kinded_model):
        assert kinded_model.enclosing_scope_of_kind("/p/x.ivy", "entry_point") is None

    def test_active_entry_point_does_not_enclose_itself(self, kinded_model):
        kinded_model.set_active_test(_ENTRY_A)
        assert kinded_model.enclosing_scope_of_kind(_ENTRY_A, "entry_point") is None

    def test_active_harness_does_not_enclose_itself(self, kinded_model):
        kinded_model.set_active_test(_HARNESS)
        assert kinded_model.enclosing_scope_of_kind(_HARNESS, "harness") is None


_LONE_HARNESS = "/p/stack/lone_verify.ivy"
_LONE_HARNESS_LIB = "/p/stack/lone_lib.ivy"


@pytest.fixture
def target_model(kinded_model):
    """The kinded model, plus a harness no entry point includes, and its library."""
    kinded_model.register_test_scope(
        _scope(_LONE_HARNESS, {_LONE_HARNESS_LIB}, "harness")
    )
    return kinded_model


class TestTesterTarget:
    """Only a test entry point is compiled as a tester."""

    def test_an_entry_point_is_its_own_target(self, target_model):
        assert target_model.tester_target(_ENTRY_B) == _ENTRY_B

    def test_a_module_targets_the_first_enclosing_entry_point_by_path(
        self, target_model
    ):
        assert target_model.tester_target(_SHARED) == _ENTRY_A

    def test_the_active_entry_point_is_preferred(self, target_model):
        target_model.set_active_test(_ENTRY_B)
        assert target_model.tester_target(_SHARED) == _ENTRY_B

    def test_an_active_harness_is_passed_over(self, target_model):
        target_model.set_active_test(_HARNESS)
        assert target_model.tester_target(_SHARED) == _ENTRY_A

    def test_a_harness_an_entry_point_includes_targets_that_entry_point(
        self, target_model
    ):
        assert target_model.tester_target(_HARNESS) == _ENTRY_B

    def test_a_harness_no_entry_point_includes_has_no_target(self, target_model):
        assert target_model.tester_target(_LONE_HARNESS) is None

    def test_a_module_under_a_harness_only_has_no_target(self, target_model):
        assert target_model.tester_target(_LONE_HARNESS_LIB) is None

    def test_a_file_in_no_scope_has_no_target(self, target_model):
        assert target_model.tester_target("/p/x.ivy") is None


class TestCheckTarget:
    """A file with a scope, else an enclosing entry point, else a harness."""

    def test_an_entry_point_is_its_own_target(self, target_model):
        assert target_model.check_target(_ENTRY_B) == _ENTRY_B

    def test_a_harness_is_its_own_target_even_inside_an_entry_point(self, target_model):
        assert target_model.check_target(_HARNESS) == _HARNESS

    def test_a_lone_harness_is_its_own_target(self, target_model):
        assert target_model.check_target(_LONE_HARNESS) == _LONE_HARNESS

    def test_a_module_targets_an_enclosing_entry_point_first(self, target_model):
        assert target_model.check_target(_SHARED) == _ENTRY_A

    def test_an_entry_point_comes_before_the_active_harness(self, target_model):
        target_model.set_active_test(_HARNESS)
        assert target_model.check_target(_SHARED) == _ENTRY_A

    def test_the_active_entry_point_is_preferred(self, target_model):
        target_model.set_active_test(_ENTRY_B)
        assert target_model.check_target(_SHARED) == _ENTRY_B

    def test_a_module_under_a_harness_only_targets_that_harness(self, target_model):
        assert target_model.check_target(_LONE_HARNESS_LIB) == _LONE_HARNESS

    def test_a_file_in_no_scope_has_no_target(self, target_model):
        assert target_model.check_target("/p/x.ivy") is None


class TestRemapPathsKeepsKind:
    @pytest.mark.parametrize("kind", ["entry_point", "harness"])
    def test_kind_survives_a_remap(self, tmp_path, kind):
        model = ScopedRequirementModel()
        relative = "quic_tests/a_test.ivy"
        model.register_test_scope(_scope(relative, set(), kind))

        model.remap_paths(str(tmp_path))

        (remapped,) = model.list_test_files()
        assert remapped != relative
        assert model.get_test_scope(remapped).kind == kind


class TestAGraphMovesFromOnePlaceToAnother:
    @pytest.mark.parametrize("place", ["checkout", "check:out"])
    def test_what_names_a_file_follows_and_nothing_else_does(self, tmp_path, place):
        """The ids, edges and write sites; a requirement of an RFC names no file."""
        built, read = (tmp_path.resolve() / name / place for name in ("from", "to"))
        file = str(built / "p/a.ivy")
        model = ScopedRequirementModel()
        model.add_state_var(StateVarNode("/n", "n", "n", file, 0, protocol=""))
        init = StateWrite(var="n", file=file, line=8, action="")
        model.add_file_requirements(file, [_make_req(file, 4)], [init])
        model.add_edge(f"{file}:4", EdgeType.COVERS, "rfc9000:4.1")

        def files_open_with(folder: str) -> None:
            moved = f"{folder}a.ivy"
            assert model.requirements[f"{moved}:4"].id == f"{moved}:4"
            assert set(model.edges) == {
                (f"{moved}:4", EdgeType.COVERS, "rfc9000:4.1"),
                (f"{moved}:8:write:n", EdgeType.WRITES, "/n"),
            }
            assert model.write_sites == {(f"{moved}:8:write:n", "/n"): [(moved, 8)]}

        model.make_relative(str(built / "p"))
        files_open_with("")
        model.remap_paths(str(read / "p"))
        files_open_with(f"{read}/p/")
