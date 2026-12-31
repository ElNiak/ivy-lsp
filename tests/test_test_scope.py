"""Tests for TestScope computation and role detection."""

import pytest

from ivy_lsp.core.analysis.test_scope import (
    ExportImportInfo,
    TestScope,
    detect_test_role,
    is_placed_as_test,
    scope_kind,
)


class TestDetectTestRole:
    def test_server_behavior_means_server_tester(self):
        closure = frozenset(
            {
                "/quic/quic_tests/quic_client_test.ivy",
                "/test/ivy_quic_server_behavior.ivy",
                "/test/quic_types.ivy",
            }
        )
        assert detect_test_role(closure) == "server"

    def test_client_behavior_means_client_tester(self):
        closure = frozenset(
            {
                "/test/quic_server_test.ivy",
                "/test/ivy_quic_client_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "client"

    def test_mim_behavior(self):
        closure = frozenset(
            {
                "/test/quic_mim_test.ivy",
                "/test/ivy_quic_mim_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "mim"

    def test_unknown_when_no_behavior_file(self):
        closure = frozenset({"/test/quic_types.ivy", "/test/quic_frame.ivy"})
        assert detect_test_role(closure) == "unknown"

    def test_empty_closure(self):
        assert detect_test_role(frozenset()) == "unknown"

    def test_mim_entity_file_not_misclassified(self):
        """Entity file ivy_quic_mim.ivy should NOT trigger mim classification."""
        closure = frozenset(
            {
                "/test/quic_client_test.ivy",
                "/test/ivy_quic_server_behavior.ivy",
                "/test/ivy_quic_mim.ivy",  # entity, not behavior
                "/test/quic_types.ivy",
            }
        )
        assert detect_test_role(closure) == "server"

    def test_mim_behavior_takes_priority(self):
        """When mim_behavior AND server_behavior present, mim wins."""
        closure = frozenset(
            {
                "/test/quic_client_test_mim.ivy",
                "/test/ivy_quic_mim_behavior.ivy",
                "/test/ivy_quic_server_behavior.ivy",
                "/test/ivy_quic_mim.ivy",
            }
        )
        assert detect_test_role(closure) == "mim"

    def test_man_in_the_middle_naming(self):
        """APT-style man_in_the_middle naming should classify as mim."""
        closure = frozenset(
            {
                "/test/minip_mim_test_delay.ivy",
                "/test/ivy_man_in_the_middle_minip_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "mim"

    def test_entity_and_shim_mim_ignored(self):
        """Both entity and shim mim files should be ignored for role detection."""
        closure = frozenset(
            {
                "/quic/quic_tests/quic_client_test.ivy",
                "/test/ivy_quic_server_behavior.ivy",
                "/test/ivy_quic_mim.ivy",  # entity
                "/test/ivy_quic_shim_mim.ivy",  # shim
                "/test/ivy_quic_victim.ivy",
            }
        )
        assert detect_test_role(closure) == "server"

    def test_deterministic_across_runs(self):
        """Result must be identical regardless of FrozenSet iteration order."""
        closure = frozenset(
            {
                "/test/quic_client_test.ivy",
                "/test/ivy_quic_server_behavior.ivy",
                "/test/ivy_quic_mim.ivy",
                "/test/ivy_quic_shim_mim.ivy",
                "/test/quic_types.ivy",
                "/test/quic_frame.ivy",
                "/test/quic_packet.ivy",
                "/test/attack_connection.ivy",
            }
        )
        results = {detect_test_role(closure) for _ in range(100)}
        assert results == {"server"}

    def test_realistic_quic_client_closure(self):
        """Realistic QUIC client test closure with all common entity/shim files."""
        closure = frozenset(
            {
                "quic_tests/client_tests/quic_client_test.ivy",
                "quic_entities_behavior/ivy_quic_server_behavior.ivy",
                "quic_entities_behavior/quic_endpoint.ivy",
                "quic_entities/ivy_quic_client.ivy",
                "quic_entities/ivy_quic_server.ivy",
                "quic_entities/ivy_quic_mim.ivy",
                "quic_entities/ivy_quic_victim.ivy",
                "quic_entities/ivy_quic_client_server.ivy",
                "quic_shims/ivy_quic_shim_server.ivy",
                "quic_shims/quic_shim.ivy",
                "quic_attacks_stack/attack_connection.ivy",
                "quic_attacks_stack/forged_quic_packet.ivy",
                "quic_stack/quic_types.ivy",
                "quic_stack/quic_frame.ivy",
                "quic_stack/quic_packet.ivy",
                "quic_stack/quic_connection.ivy",
            }
        )
        # A client test's tester plays the server.
        assert detect_test_role(closure) == "server"

    def test_bgp_speaker_behavior_means_peer_tester(self):
        closure = frozenset(
            {
                "/bgp/bgp_tests/bgp_peer_test.ivy",
                "/test/ivy_bgp_speaker_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "peer"

    def test_peer_behavior_means_peer_tester(self):
        closure = frozenset(
            {
                "/test/proto_peer_test.ivy",
                "/test/ivy_proto_peer_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "peer"

    def test_two_clients_behavior_means_client_tester(self):
        closure = frozenset(
            {
                "/test/quic_server_test_two_clients.ivy",
                "/test/ivy_quic_two_clients_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "client"

    def test_n_clients_behavior_means_client_tester(self):
        closure = frozenset(
            {
                "/test/quic_server_test_n_clients.ivy",
                "/test/ivy_quic_n_clients_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "client"

    def test_peer_and_client_signals_are_unknown(self):
        closure = frozenset(
            {
                "/test/proto_test.ivy",
                "/test/ivy_proto_peer_behavior.ivy",
                "/test/ivy_proto_client_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "unknown"

    def test_peer_and_server_signals_are_unknown(self):
        closure = frozenset(
            {
                "/test/proto_test.ivy",
                "/test/ivy_bgp_speaker_behavior.ivy",
                "/test/ivy_proto_server_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "unknown"

    def test_mim_takes_priority_over_peer(self):
        """Guard: mim keeps precedence over a peer signal."""
        closure = frozenset(
            {
                "/test/proto_mim_test.ivy",
                "/test/ivy_proto_mim_behavior.ivy",
                "/test/ivy_bgp_speaker_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "mim"

    def test_client_and_server_signals_are_unknown(self):
        """Guard: two different parts read unknown."""
        closure = frozenset(
            {
                "/test/quic_test.ivy",
                "/test/ivy_quic_client_behavior.ivy",
                "/test/ivy_quic_server_behavior.ivy",
            }
        )
        assert detect_test_role(closure) == "unknown"


class TestTestScopeCreation:
    def test_create_scope(self):
        scope = TestScope(
            test_file="/quic/quic_tests/quic_server_test.ivy",
            include_closure=frozenset(
                {
                    "/quic/quic_tests/quic_server_test.ivy",
                    "/quic/quic_stack/quic_types.ivy",
                }
            ),
            exported_actions=frozenset({"quic.send", "quic.recv"}),
            imported_actions=frozenset({"tls.handshake"}),
            tester_role="client",
            kind="entry_point",
        )
        assert scope.test_file == "/quic/quic_tests/quic_server_test.ivy"
        assert len(scope.include_closure) == 2
        assert "quic.send" in scope.exported_actions
        assert scope.tester_role == "client"

    def test_action_in_scope(self):
        scope = TestScope(
            test_file="/quic/quic_tests/quic_test.ivy",
            include_closure=frozenset({"/quic/quic_tests/quic_test.ivy"}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        assert scope.is_action_exported("quic.send") is True
        assert scope.is_action_exported("quic.recv") is False

    def test_file_in_scope(self):
        scope = TestScope(
            test_file="/quic/quic_tests/quic_test.ivy",
            include_closure=frozenset(
                {"/quic/quic_tests/quic_test.ivy", "/quic/quic_stack/quic_types.ivy"}
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        assert scope.is_file_in_scope("/quic/quic_stack/quic_types.ivy") is True
        assert scope.is_file_in_scope("/other/file.ivy") is False


class TestPlacement:
    def test_tests_folder_and_test_name_is_placed(self):
        assert is_placed_as_test("quic_tests/server_tests/quic_server_test_stream.ivy")

    def test_any_folder_on_the_path_counts(self):
        assert is_placed_as_test("quic_tests/helpers/quic_server_test_stream.ivy")

    def test_folder_with_a_trailing_space_is_placed_through_its_parent(self):
        assert is_placed_as_test("apt_tests/attacker_client_tests /x_test.ivy")

    def test_trailing_space_folder_alone_is_not_placed(self):
        assert not is_placed_as_test("attacker_client_tests /x_test.ivy")

    def test_name_without_test_is_not_placed(self):
        assert not is_placed_as_test(
            "bgp_tests/verification/bgp_verify_error_queue.ivy"
        )

    def test_test_name_outside_a_tests_folder_is_not_placed(self):
        assert not is_placed_as_test("tls_stack/tls_test.ivy")

    def test_file_name_ending_in_tests_is_not_a_folder(self):
        assert not is_placed_as_test("quic_stack/quic_tests")

    def test_file_at_the_root_is_not_placed(self):
        assert not is_placed_as_test("quic_server_test.ivy")


def _row(path, exports=()):
    return ExportImportInfo(file=path, exports=list(exports))


class TestScopeKind:
    def test_placed_with_exports_in_its_closure_is_an_entry_point(self):
        own = _row("t_test.ivy")
        base = _row("base_test.ivy", exports=["send"])
        assert scope_kind(True, own, [own, base]) == "entry_point"

    def test_placed_without_exports_anywhere_has_no_scope(self):
        own = _row("t_test.ivy")
        assert scope_kind(True, own, [own, _row("lib.ivy")]) is None

    def test_unplaced_with_own_exports_is_a_harness(self):
        own = _row("verify.ivy", exports=["step"])
        assert scope_kind(False, own, [own]) == "harness"

    def test_unplaced_with_exports_only_in_an_include_has_no_scope(self):
        own = _row("lib.ivy")
        assert scope_kind(False, own, [own, _row("b.ivy", exports=["x"])]) is None

    def test_placed_with_own_exports_is_an_entry_point(self):
        own = _row("quic_server_test.ivy", exports=["send"])
        assert scope_kind(True, own, [own]) == "entry_point"


class TestScopeCarriesKind:
    def test_kind_has_no_default(self):
        with pytest.raises(TypeError):
            TestScope(
                test_file="/t.ivy",
                include_closure=frozenset(),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="unknown",
            )

    def test_kind_is_kept(self):
        scope = TestScope(
            test_file="/v.ivy",
            include_closure=frozenset({"/v.ivy"}),
            exported_actions=frozenset({"step"}),
            imported_actions=frozenset(),
            tester_role="unknown",
            kind="harness",
        )
        assert scope.kind == "harness"
