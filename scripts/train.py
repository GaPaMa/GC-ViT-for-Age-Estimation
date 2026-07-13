#!/usr/bin/env python
"""Train GC-ViT using an author-style Python configuration file."""

from age_estimation import AgeEstimationTrainer, parse_configs


def main() -> None:
    configs = parse_configs(training=True)
    AgeEstimationTrainer(configs)()


if __name__ == "__main__":
    main()
