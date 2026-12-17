"""Audit the final notebook against every mandatory Midterm PDF category."""
from pathlib import Path
import json
import zipfile
import nbformat

root = Path(__file__).resolve().parent
notebook = nbformat.read(root / 'midterm_dl.ipynb', as_version=4)
nbformat.validate(notebook)
source = '\n'.join(c.source for c in notebook.cells)
report = json.loads((root / 'outputs' / 'report_summary.json').read_text(encoding='utf-8'))
records = []

def check(requirement, passed, evidence):
    records.append({'Requirement': requirement, 'Passed': bool(passed), 'Evidence': evidence})

headings = ['## Title','## Abstract','## 1. Introduction','### 1.1 Problem Definition',
    '### 1.2 Motivation','### 1.3 Proposed Approach','## 2. Data and Preprocessing',
    '### 2.1 Dataset Description','### 2.2 Class Distribution','### 2.3 Train / Validation / Test Split',
    '### 2.4 Preprocessing','### 2.5 Data Augmentation','## 3. Methods','### 3.1 MLP Baseline',
    '### 3.2 Custom CNN','### 3.3 Convolution Settings and Output-Size Calculation',
    '### 3.4 Transfer Learning Model','### 3.5 Loss Function and Training Setup',
    '## 4. Optimization and Training Analysis','### 4.1 Optimizer Comparison','### 4.2 Training Curves',
    '### 4.3 Regularization / Training Dynamics Experiment','## 5. Experiments and Results',
    '### 5.1 MLP Results','### 5.2 CNN Results','### 5.3 Transfer Learning Results',
    '### 5.4 Final Model Comparison','### 5.5 Confusion Matrix','### 5.6 Parameter Counts and Training Time',
    '### 5.7 Feature Visualization','### 5.8 Discussion','## 6. Conclusion',
    '### 6.1 Summary of Findings','### 6.2 Limitations','### 6.3 Possible Improvements']
check('All report headings, in requested order', all(h in source for h in headings)
      and [source.index(h) for h in headings] == sorted(source.index(h) for h in headings), headings)
check('Problem input, target classes, objective, and motivation',
      all(t in source for t in ['32×32 RGB','ten logits','multiclass image classification','hierarchical']), '1.1–1.3')
metadata = json.loads((root / 'outputs' / 'dataset_metadata.json').read_text(encoding='utf-8'))
check('Dataset source, samples, classes, dimensions, channels, distribution, and split',
      len(metadata['classes'])==10 and [metadata[k] for k in ['train','validation','test']]==[45000,5000,10000]
      and 'cs.toronto.edu' in source, '2.1–2.3; dataset_metadata.json; dataset_distribution.csv/png')
check('Preprocessing and training-only augmentation',
      all(t in source for t in ['transforms.ToTensor()', 'RandomCrop(32, padding=4)',
                                 'RandomHorizontalFlip()', 'small_eval_transform', 'imagenet_norm']), '2.4–2.5')
check('MLP two hidden layers; activations, loss, optimizer, learning rate, and epochs',
      all(t in source for t in ['hidden_sizes=(512,256)','nn.ReLU()', 'cross_entropy','0.001','10 epochs']), '3.1; 3.5')
check('CNN two convolution layers, activations, pooling, classifier, settings',
      all(t in source for t in ['nn.Conv2d(3,32,3,stride=1,padding=1)',
          'nn.Conv2d(32,64,3,stride=1,padding=1)','nn.MaxPool2d(2,2)','nn.Linear(64*8*8,128)']), '3.2')
check('Explicit numerical output feature-map calculation',
      all(t in source for t in ['(32+2\\cdot1-3)/1','64×8×8','4096','\\frac','\\rfloor'])
      and not any(chr(12) in c.source or chr(13) in c.source for c in notebook.cells if c.cell_type=='markdown'), '3.3')
check('Automatic trainable parameter counts', 'sum(p.numel() for p in model.parameters() if p.requires_grad)' in source,
      '3.1–3.4; 5.4; 5.6; architecture_parameters.csv')
completed = report['completed_experiments']
check('Three full controlled optimizer experiments',
      all(completed.get(k)==10 for k in ['cnn_sgd','cnn_rmsprop','cnn_adam']) and 'len(initializations) == 1' in source,
      '4.1–4.2; optimizer_comparison.csv; shared loss/validation-accuracy figures')
check('Optimizer loss, validation/test accuracy, convergence, and measured time',
      all(t in source for t in ['optimizer_loss_comparison.png','optimizer_accuracy_comparison.png',
                                 'Observed loss-increase counts','Training Time (s)']), '4.1–4.2')
check('Dropout training dynamics and generalization analysis', completed.get('cnn_dropout')==10
      and "dropout=.5" in source and 'Final Train-Val Gap (pp)' in source,
      '4.3; dropout_comparison.csv/png; actual gap, accuracy, and convergence discussion')
check('Pretrained modern CNN; replaced classifier; actual fine-tuning; transfer explanation',
      completed.get('resnet18')==6 and all(t in source for t in ['IMAGENET1K_V1','nn.Linear(network.fc.in_features, 10)',
        "name.startswith('layer4.')", 'partial fine-tuning', 'source task']), '3.4; 5.3; transfer_stages.csv')
check('Quantitative MLP/CNN/transfer comparison with test accuracy, parameters, times',
      len(report['final_comparison'])==3 and all('Test Accuracy (%)' in row and 'Trainable Parameters' in row
      and 'Training Time (s)' in row for row in report['final_comparison']), '5.4–5.6; model_comparison.csv/png')
figures = ['mlp_training_curves.png','cnn_training_curves.png','transfer_training_curves.png',
           'confusion_matrix.png','cnn_filters.png','cnn_activation_maps.png']
check('All model train/validation loss curves and labeled confusion matrix',
      all((root/'outputs'/f).exists() for f in figures[:4]) and 'display_labels=classes' in source, '5.1–5.5')
check('Complexity/training cost/performance trade-off discussed from actual values',
      all(t in report['discussion'] for t in ['parameter','Frozen weights','cost']), '5.6; 5.8')
check('At least eight learned filters and activation maps for at least two images, with interpretation',
      all((root/'outputs'/f).exists() for f in figures[4:]) and 'size=3,replace=False' in source
      and 'color contrasts' in source, '5.7; activation_samples.csv; two displayed figures')
check('Abstract within 300 words and conclusion covers findings, limitations, improvements',
      len(report['abstract'].split())<=300 and all(t in source for t in ['CPU-only','Possible Improvements','Single-seed']),
      'Abstract; 6.1–6.3; computed report_summary.json')
check('No speculative Endterm implementation', 'no unknown' in source and 'not completed experiments' in source,
      'Title; 1.3; 6.3')
code_cells = [c for c in notebook.cells if c.cell_type=='code']
errors = [o for c in code_cells for o in c.get('outputs',[]) if o.get('output_type')=='error']
image_outputs = [o for c in code_cells for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})]
check('Entire notebook executed without errors; plots/tables/results embedded',
      all(c.execution_count is not None for c in code_cells) and not errors and len(image_outputs)>=11,
      {'code_cells':len(code_cells), 'errors':len(errors), 'embedded_image_outputs':len(image_outputs)})
check('Dataset loading/download code included; one notebook; reusable utilities',
      all(t in source for t in ['download=False','download=True','def train_one_epoch(', 'def evaluate(',
                                'def fit(', 'def save_checkpoint(', 'def load_checkpoint('])
      and len(list(root.glob('*.ipynb')))==1, '2.1; 3.5')
verification = json.loads((root / 'outputs' / 'training_utility_verification.json').read_text(encoding='utf-8'))
check('Resume, completed reuse, matching configuration, frozen BN, and trainable layer verification',
      all(verification.values()), verification)
dataset_reuse = json.loads((root / 'outputs' / 'dataset_reuse_verification.json').read_text(encoding='utf-8'))
check('Existing original CIFAR-10 reused with download=False; absolute Windows paths',
      dataset_reuse['passed'] and dataset_reuse['all_calls_download_false']
      and dataset_reuse['original_dataset_reused']==metadata['data_path']
      and not any(t in source for t in ['D:DeepLearningdata', 'D:Deep Learningdata']),
      'dataset_reuse_verification.json; loader rejects any download during the cache-reuse check')
checkpoint_metrics = json.loads((root / 'outputs' / 'checkpoint_metric_verification.json').read_text(encoding='utf-8'))
check('Final and selected checkpoints reproduce recorded validation metrics',
      len(checkpoint_metrics)==6 and all(item['passed'] for item in checkpoint_metrics),
      'checkpoint_metric_verification.json; full validation sets evaluated from saved weights')
check('Same split and reproducibility audit passed',
      all(json.loads((root/'outputs'/'requirement_audit.json').read_text(encoding='utf-8')).values()),
      'split_indices.npz; data/split hashes; seeded code; requirement_audit.json')
archive_path = root / 'Mariyam Anuar IT-2404.ZIP'
check('Submission filename includes the student name and group from the existing homework',
      archive_path.name=='Mariyam Anuar IT-2404.ZIP' and 'Mariyam Anuar' in source and 'IT-2404' in source,
      'Title; filename matches FirstName LastName GroupNumber.ZIP convention')
with zipfile.ZipFile(archive_path) as archive:
    names = set(archive.namelist())
    check('ZIP submission, notebook, PDF, dependencies, outputs, and checkpoints',
          {'midterm_dl.ipynb','requirements.txt','Deep_Learning_Midterm.pdf','run_notebook.py'}.issubset(names)
          and any(n.startswith('outputs/') for n in names) and any(n.startswith('checkpoints/') for n in names),
          archive_path.name)
    check('ZIP integrity and notebook identical to verified file', archive.testzip() is None
          and archive.read('midterm_dl.ipynb')==(root/'midterm_dl.ipynb').read_bytes(), 'ZIP CRC and notebook bytes')
check('Oral-defense and naming instructions included', '40% to oral defense' in source
      and 'FirstName LastName GroupNumber.ZIP' in source, 'Title; submission instructions')
path = root / 'outputs' / 'pdf_requirement_audit.json'
path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
failed = [r for r in records if not r['Passed']]
assert not failed, failed
print('PDF requirement audit passed:', len(records), 'checks; embedded plots:', len(image_outputs))
