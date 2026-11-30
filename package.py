"""Create a source-only distributable. Never include data or environments."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
ROOT = Path(__file__).resolve().parent
FILES = ['app.py', 'ner.py', 'replacements.py', 'anonymizer.py', 'requirements.txt', 'README.md', 'VERIFICATION.md', 'LICENSE', 'NOTICE', '.gitignore', 'start.command', 'start.bat', 'package.py', 'templates/index.html', 'static/app.js', 'static/style.css', 'tests/test_app.py', 'tests/test_ner.py', 'tests/test_replacements.py', 'tests/test_exclusions.py']
if __name__ == '__main__':
    output = ROOT.parent / 'reflection-anonymizer-source.zip'
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, 'reflection-anonymizer/' + name)
    print(output)
