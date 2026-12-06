"""Run the predeclared zero-penalty public play guard."""
from evaluate import PROFILE, main

PROFILE["impossible"] = ("public", 0)

if __name__ == "__main__":
    main()
