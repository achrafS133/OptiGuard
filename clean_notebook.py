import json

notebook_path = r'c:\Users\MSI\Desktop\OptiGuard\notebooks\01_eda.ipynb'

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Clean up outputs and execution counts
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=4)
    print("Notebook cleaned successfully.")

except Exception as e:
    print(f"Error: {e}")
