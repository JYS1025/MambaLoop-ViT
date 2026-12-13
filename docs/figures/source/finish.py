"""Finish the newly generated diagrams. Never run on a manually edited presentation."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as ET

NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def finish(directory: Path, name: str):
    # Explicit script size is inherited from the base run. LibreOffice and PowerPoint
    # apply the script reduction themselves. Use a smaller shift than PptxGenJS's 40%.
    with ZipFile(directory / (name + ".raw.pptx")) as src:
        parts = {key: src.read(key) for key in src.namelist()}
    part = "ppt/slides/slide1.xml"
    slide = ET.fromstring(parts[part])
    for shape in slide.findall(".//p:sp", NS):
        label = shape.find("p:nvSpPr/p:cNvPr", NS).get("name")
        for run in shape.findall(".//a:rPr[@baseline='-40000']", NS):
            run.set("baseline", "-18000")
        geom = shape.find("p:spPr/a:prstGeom", NS)
        if geom is not None and geom.get("prst") == "roundRect":
            # At 50% corner radius a square is circular, retaining its four anchor sites.
            radius = "50000" if label in ("multiply", "add") else "9000"
            ET.SubElement(geom.find("a:avLst", NS), ET.QName(NS["a"], "gd"), name="adj", fmla="val " + radius)
    parts[part] = ET.tostring(slide, encoding="UTF-8", xml_declaration=True, standalone=True)
    with ZipFile(directory / (name + ".pptx"), "x", compression=ZIP_DEFLATED) as out:
        for key, content in parts.items():
            out.writestr(key, content)


if __name__ == "__main__":
    for variant in ("bimamba", "gru", "architecture"):
        finish(Path(sys.argv[1]), variant)
