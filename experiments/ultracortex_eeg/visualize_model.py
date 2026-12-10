"""
Diagram of the experiment's model (model.png), drawn with visualkeras (optional dependency: uv sync --extra viz).

Usage:
    uv run python experiments/ultracortex_eeg/visualize_model.py [--save model.png]
"""
import argparse
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import matplotlib.pyplot as plt
import visualkeras

from model import build_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', metavar='PNG', help='Save the diagram instead of showing it')
    args = parser.parse_args()

    image = visualkeras.layered_view(build_model(), legend=True, show_dimension=True)
    if args.save:
        image.save(args.save)
    else:
        plt.imshow(image)
        plt.axis('off')
        plt.show()
