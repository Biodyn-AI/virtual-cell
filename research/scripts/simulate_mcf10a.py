"""Run the MCF10A model with study-tested expression settings and an optional finite translation loads."""
from simulate_dusp6_feedback import main


if __name__ == '__main__':
    main(select_egf_profile=True)
