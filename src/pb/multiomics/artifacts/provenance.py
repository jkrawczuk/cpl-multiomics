"""Source fingerprints for the classifier implementations used by a run."""
import hashlib
from pathlib import Path
import pb.cpl


def classifier_source_hashes():
    root = Path(pb.cpl.__file__).parent
    return {f"pb/cpl/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.glob('*.py'))}


def multiomics_source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {"pb/multiomics/"+str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*.py'))}
