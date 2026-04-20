"""
Helper functions for the user interface
"""

from common.model import ForecastingModel
import os
import inspect
import importlib

def get_model_class_interactive() -> type[ForecastingModel]:
    """
    Get a model class from the available models in common.models by asking the user to choose one from a list of options.
    """
    model_class = None
    models_dir = "common/models"
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".py") and f != "__init__.py"]
    model_files.sort()  # sort alphabetically
    model_files.sort(key=lambda f: f.split("_")[-1]) # sort by the topology, so that e.g. *_ann.py are grouped together
    while model_class is None:
        model_choice = input(f"Enter the number for the model to load from the following options:\n{'\n'.join(f'{i+1}: {f}' for i, f in enumerate(model_files))}\n")
        if model_choice not in [str(i+1) for i in range(len(model_files))]:
            print(f"Invalid choice: {model_choice}. Please choose a valid model file from the list.")
            continue
        model_name = model_files[int(model_choice)-1][:-3]  # remove .py extension
        module = importlib.import_module(f"common.models.{model_name}")
        model_class = module.model_class  # every model file should define a variable model_class that points to the model class defined in that file
    print(f"Loaded model class: {model_class.__name__}")
    return model_class

def get_preloaded_model_interactive() -> ForecastingModel:
    """
    Get a model instance with pretrained weights from the weights in models/* by asking the user to choose one from a list of options.
    Assumes that the weight files begin with the name of the model file they correspond to, e.g. only_24h_ann_long_train.pth corresponds to only_24h_ann.py.
    """
    model_class = get_model_class_interactive()
    model_name = os.path.splitext(os.path.basename(inspect.getfile(model_class)))[0]  # get the file name without the .py extension
    weight_files = [f for f in os.listdir("models") if f.startswith(model_name) and f.endswith(".pth")]
    if not weight_files:
        print(f"Generic loader could not find any weight files for {model_name}. Using default weights path.")
        return model_class.load_model()  # use default path
    
    if len(weight_files) == 1:
        print(f"Found one weight file for {model_name}: {weight_files[0]}. Loading model from that file.")
        return model_class.load_model(os.path.join("models", weight_files[0]))
    
    while True:
        print(f"Found the following weight files for {model_name}:\n{'\n'.join(f'{i+1}: {f}' for i, f in enumerate(weight_files))}")
        file_choice = input(f"Choose a file to load the model from (enter the number for the file, or press Enter to use default path): ")
        if not file_choice:
            return model_class.load_model()  # use default path
        if file_choice not in [str(i+1) for i in range(len(weight_files))]:
            print(f"Invalid choice: {file_choice}. Please choose a valid weight file from the list.")
            continue
        return model_class.load_model(os.path.join("models", weight_files[int(file_choice)-1]))