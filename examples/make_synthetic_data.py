"""Generate fictional monthly inputs for the public walk-forward demo."""

from pathlib import Path

from sp500.demo import make_synthetic_data


def main():
    path = Path("output/demo/synthetic_monthly.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_data().to_csv(path)
    print(f"Wrote fictional data to {path}")


if __name__ == "__main__":
    main()
