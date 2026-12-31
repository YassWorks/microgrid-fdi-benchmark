from app.scripts import train_all


def test_jobs_are_unique_and_wait_for_the_models_they_read():
    jobs = train_all.build_jobs()
    names = [job.name for job in jobs]
    assert len(names) == len(set(names))
    for job in jobs:
        read = {
            arg.removeprefix("models/") for arg in job.args if arg.startswith("models/")
        }
        assert read == set(job.needs)
        assert set(job.needs) <= set(names)


def test_failed_job_blocks_only_what_depends_on_it(tmp_path, monkeypatch):
    monkeypatch.setattr(train_all, "MODELS", tmp_path)
    monkeypatch.setattr(train_all.time, "sleep", lambda seconds: None)
    finished = train_all.Job("finished", ["--help"])
    (tmp_path / "finished.done").touch()
    jobs = [
        finished,
        train_all.Job("bad", ["no_such_role"]),
        train_all.Job("blocked", ["--help"], ["bad"]),
        train_all.Job("good", ["--help"], ["finished"]),
    ]
    assert train_all.run(jobs, workers=2) == ["bad"]
    assert (tmp_path / "good.done").exists()
    assert not (tmp_path / "blocked.done").exists()
