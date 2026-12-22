# src package -- neuralnet.py is the library, train.py runs the training.


if __name__ == "__main__":
    import sys as _sys

    _help = ("src -- package marker for the from-scratch neural network.\n"
             "This is a library package: import its modules (for example "
             "src.nn or src.neuralnet) from your own code instead of "
             "running this file directly. Running it directly only prints "
             "this help and does no training or file writing.")
    if _sys.argv[1:] and _sys.argv[1:] not in (["-h"], ["--help"]):
        print(_help, file=_sys.stderr)
        raise SystemExit(2)
    print(_help)
