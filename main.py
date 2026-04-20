"""
Generalized runner for the project. Takes a step to run from the command line, or prompts for one if not provided, and runs that step.
The steps are defined in the steps/ directory, and are prefixed with a 2-digit number to indicate order.
"""

import sys
import importlib
import os

STEPS_CATEGORIES = {
    '0': "Data loading and preprocessing",
    '1': "Model training and evaluation",
    '2': "Cross-comparison and analysis"
}

def main():
    steps_module_names = [f[:-3] for f in os.listdir("steps") if f.endswith(".py") and f != "__init__.py"]
    steps_module_names.sort()  # Ensure steps are in order based on their prefix

    if len(sys.argv) > 1:
        step_choice = sys.argv[1]
    else:
        print("Available steps:")
        # do some wrangling to make the interface nicer by making the step numbers sequential
        cur_step_num = 0
        cur_step_cat = None
        step_ids = {}
        for step_module_name in steps_module_names:
            if cur_step_cat is None or not step_module_name.startswith(cur_step_cat):
                cur_step_cat = step_module_name[0]
                print(f"\n=== {STEPS_CATEGORIES.get(cur_step_cat, 'Other')} ===")
                cur_step_num = int(cur_step_cat) * 10  # reset step number to the first number in the category
            print(f"{cur_step_num}: {step_module_name[3:]}")
            step_ids[str(cur_step_num)] = step_module_name
            cur_step_num += 1
        print()
        step_choice_num = input("Enter the number of the step to run: ")
        step_choice = step_ids.get(step_choice_num)
        if step_choice is None:
            print("Invalid step choice, try again.")
            return
    
    
    step_module = importlib.import_module(f"steps.{step_choice}")
    print(f"============= Running step ============")
    print()
    step_module.main()
    print()
    print("============= Step complete =============")
    if len(sys.argv) >= 2:
        print("Exiting since a step was provided as a command line argument.")
        sys.exit(0)
    cont_choice = input("Run another step? (y/n): ")
    if cont_choice.lower() != 'y':
        print("Exiting.")
        sys.exit(0)
    print("Select the next step to run, or press Ctrl+C to exit.")
    print()

if __name__ == "__main__":
    while True:
        main()