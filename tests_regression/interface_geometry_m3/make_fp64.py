from pathlib import Path
import re
import sys

root, target = map(Path, sys.argv[1:])
for name in ("force/interface_nep.cu", "force/interface_nep.cuh", "force/interface_nep_small_box.cuh",
             "utilities/nep_utilities.cuh", "utilities/nep_parameters.cuh"):
    text = (root / "src" / name).read_text()
    text = re.sub(r"\bfloat\b", "double", text)
    text = text.replace("const double temperature,", "const float temperature,")
    text = re.sub(r"(?<=\d)[fF]\b", "", text)
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)
