"""Generate a separate raw-enwik9 Flex encoder with optional CUDA offload."""
from pathlib import Path
import shutil

root = Path('.experiments/flex')
build = root / 'cuda-full'
release = root / 'cmix-max-flex-1.2'
device = root / 'cuda'
shutil.copytree(release, build, dirs_exist_ok=True)
for component in ('channel.h', 'model_opt.cpp', 'kda.cpp'):
    name = Path('src/tf1/opt') / component
    shutil.copyfile(device / name, build / name)
# Keep RAQ's real raw-input preprocessing, traces and termination.
for component in ('runner.cpp', 'coder/encoder.h', 'coder/encoder.cpp'):
    name = Path('src') / component
    shutil.copyfile(root/'build'/name, build/name)
if 'trace-%09' not in (build/'src/runner.cpp').read_text():
    raise ValueError('prepare the instrumented build first')
for source, target in [('dictionary/english.hints', '.hints'),
                       ('src/readalike_prepr/data/new_article_order', '.new_article_order')]:
    shutil.copyfile(release/source, build/target)
