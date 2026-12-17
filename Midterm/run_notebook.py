"""Execute and save the sole notebook after every cell, then package the submission.

Run: python -X utf8 run_notebook.py
Runs reuse matching completed experiments and resume interrupted epochs.
"""
from pathlib import Path
import json
import zipfile
import nbformat
from nbclient import NotebookClient


def finalize_report(notebook, root):
    summary_path = root / 'outputs' / 'report_summary.json'
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    for cell in notebook.cells:
        tags = cell.metadata.get('tags', [])
        if 'report-abstract' in tags:
            cell.source = '## Abstract\n\n' + summary['abstract']
        if 'report-conclusion' in tags:
            cell.source = ('## 6. Conclusion\n### 6.1 Summary of Findings\n\n'
                           'The findings below are generated from the completed experiments.')


def package(root):
    # Includes all dependencies needed beyond Python packages and the downloaded dataset.
    # The dataset itself is reused locally or downloaded by the notebook, as the PDF permits.
    path = root / 'Mariyam Anuar IT-2404.ZIP'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in ['midterm_dl.ipynb', 'requirements.txt', 'Deep_Learning_Midterm.pdf', 'run_notebook.py']:
            archive.write(root / name, name)
        for directory in ['outputs', 'checkpoints']:
            for item in sorted((root / directory).rglob('*')):
                if item.is_file() and item.suffix != '.tmp':
                    archive.write(item, str(item.relative_to(root)))
    print('Submission ZIP:', path, '| bytes:', path.stat().st_size, flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    path = root / 'midterm_dl.ipynb'
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=None, kernel_name='python3',
                            resources={'metadata': {'path': str(root)}})
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            try:
                client.execute_cell(cell, index)
            finally:
                nbformat.write(notebook, path)
            print(f'Saved cell {index+1}/{len(notebook.cells)}', flush=True)
    finalize_report(notebook, root)
    nbformat.validate(notebook)
    errors = [o for c in notebook.cells if c.cell_type == 'code'
              for o in c.get('outputs', []) if o.get('output_type') == 'error']
    assert not errors, errors
    assert all(c.execution_count is not None for c in notebook.cells if c.cell_type == 'code')
    nbformat.write(notebook, path)
    package(root)
    print('Notebook executed, report finalized, and submission packaged.', flush=True)
