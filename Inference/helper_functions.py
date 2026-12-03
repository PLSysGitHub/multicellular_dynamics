import numpy as np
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

def experimental_movie_lengths(Data_full):
    """Number of frames of each experimental movie (up to the last frame with a tracked cell).

    Movies start at frame 0 and are padded with NaN or 0 after they end.
    """
    x = Data_full[..., 0]
    tracked = (np.isfinite(x) & (x != 0)).any(axis=2)
    return [len(t) - int(np.argmax(t[::-1])) if t.any() else 0 for t in tracked]


def match_movie_durations(Data_sim, lengths):
    """Truncate simulated movie k to the duration of experimental movie k (frames after it become NaN)."""
    if Data_sim.shape[0] != len(lengths):
        raise ValueError(f"{Data_sim.shape[0]} simulated movies for {len(lengths)} experimental movies")
    Data_matched = np.array(Data_sim, dtype=float, copy=True)
    for k, length in enumerate(lengths):
        Data_matched[k, length:] = np.nan
    return Data_matched
