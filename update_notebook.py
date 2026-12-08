import json

notebook_path = r'c:\Users\MSI\Desktop\OptiGuard\notebooks\eda_update.ipynb'

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Add a new markdown cell at the beginning to indicate updates
    new_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Updated EDA Notebook\n",
            "\n",
            "This notebook is an updated version of `01_eda.ipynb` with additional analysis and improvements.\n"
        ]
    }
    
    nb['cells'].insert(0, new_cell)

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=4)
    print("Notebook updated successfully.")

except Exception as e:
    print(f"Error: {e}")
