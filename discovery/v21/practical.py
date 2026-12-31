from data import R
import random


def pairs():
    rng = random.Random(199)
    for block in (R / "practical.txt").read_text().strip().split("\n---\n"):
        names, code = block.split("\n", 1)
        names = names.split("|")
        compile(code.replace("@N1@", "2").replace("@N2@", "3"), "example", "exec")
        for i in range(36):
            yield rng.choice(
                [
                    "write a ",
                    "",
                    "give me a ",
                    "make a ",
                    "implement ",
                    "example of ",
                    "create a ",
                    "please create a ",
                    "can you write a ",
                    "how to ",
                ]
            ) + names[i % len(names)] + rng.choice(
                ["", " example", " in python", " using python", "", ""]
            ), code + "\n"


if __name__ == "__main__":
    from train import fit

    fit("practical", pairs(), 32, 160, 112, 20, 8, 24, threads=2)
