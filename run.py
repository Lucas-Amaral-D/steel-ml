import argparse
from pathlib import Path

from src import data, experiment


def main():
    parser = argparse.ArgumentParser(description="Classificação de defeitos em chapas de aço")
    parser.add_argument("etapa", choices=["dados", "explorar", "desenvolver", "congelar",
                                           "avaliar", "relatar", "notebooks"])
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    if args.local and args.etapa != "dados":
        parser.error("--local pertence à etapa dados")
    if args.etapa in {"explorar", "relatar", "notebooks"}:
        from src import presentation
        {"explorar": presentation.explore, "relatar": presentation.report,
         "notebooks": presentation.notebooks}[args.etapa]()
    else:
        {"dados": lambda: data.prepare(args.local), "desenvolver": experiment.develop,
         "congelar": experiment.freeze, "avaliar": experiment.evaluate}[args.etapa]()


if __name__ == "__main__":
    main()
