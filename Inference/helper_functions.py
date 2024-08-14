import dill as pickle
from pathlib import Path

class DataSaverLoader:
    @staticmethod
    def save_calculated_values(file_name, **kwargs):
        with open(file_name, 'wb') as f:
            pickle.dump(kwargs, f)

    @staticmethod
    def load_calculated_values(file_name):
        with open(file_name, 'rb') as f:
            return pickle.load(f)


def get_cell_type_index(cell_type):
    cell_type_index_map = {
        "MCF10A": 0,
        "HT1080": 1,
        "MDA-MB-231": 2
    }

    if cell_type not in cell_type_index_map:
        raise ValueError("Invalid cell type. Choose from 'MCF10A', 'HT1080', 'MDA-MB-231'")

    return cell_type_index_map[cell_type]

def mkdir(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)