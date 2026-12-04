from src.run import main


def test_main_runs(capsys):
    main()
    assert "skeleton OK" in capsys.readouterr().out