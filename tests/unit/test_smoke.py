from src.run import main


def test_main_runs(capsys):
    main(n=3000)
    assert "test_coverage" in capsys.readouterr().out