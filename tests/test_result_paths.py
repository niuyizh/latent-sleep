from latent_sleep.result_paths import record_result_path, resolve_result_path


def test_result_paths_resolve_after_server_migration(tmp_path):
    relative_path = "results/trajectories/tensors/example.pt"
    new_file = tmp_path / relative_path
    assert record_result_path(new_file, tmp_path) == relative_path
    assert resolve_result_path(relative_path, tmp_path) == new_file
    assert resolve_result_path("/original/server/project/" + relative_path, tmp_path) == new_file
