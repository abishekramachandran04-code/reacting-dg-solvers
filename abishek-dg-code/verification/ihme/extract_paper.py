#!/usr/bin/env python3
"""Extract published DG curves from Lv-Ihme's PDF vectors, not Cantera markers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pdfplumber

HERE = Path(__file__).resolve().parent


def trace(path):
    points = []
    for item in path:
        if item[0] == "m":
            current = np.array(item[1]); points.append(current.copy())
        elif item[0] == "l":
            current = np.array(item[1]); points.append(current.copy())
        elif item[0] == "c":
            a = current.copy(); b,c,d = map(np.array,item[1:])
            for t in np.linspace(0,1,81)[1:]:
                points.append((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d)
            current=d
        elif item[0] != "h":
            raise ValueError(f"Unsupported PDF path {item[0]}")
    return np.array(points)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"paper")
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    with pdfplumber.open(args.pdf) as doc:
        page=doc.pages[25]
        # Bounds verified against axes/tick labels on printed page 130.
        # Only blue continuous DG paths are selected; cross markers are Cantera.
        selections={
            "fig25a_temperature_phi1.csv":(314,(142.701,276.948,295.702,430.014),(1.5,3,0,3000),"T_K"),
            "fig25b_as_labelled_HO2_phi1.csv":(404,(313.537,447.784,295.702,430.014),(1.5,3,0,.02),"Y_HO2_as_printed")}
        for filename,(index,box,scale,var) in selections.items():
            curve=page.curves[index]
            if curve["stroking_color"] != (0.,0.,1.) or not curve["stroke"] or curve["fill"]:
                raise ValueError("Unexpected curve identity; do not silently digitize a different path")
            points=trace(curve["path"]); x0,x1,top,bottom=box; xmin,xmax,ymin,ymax=scale
            x=(xmin+(points[:,0]-x0)/(x1-x0)*(xmax-xmin))*.01
            y=ymin+(bottom-points[:,1])/(bottom-top)*(ymax-ymin)
            order=np.argsort(x); x,y=x[order],y[order]
            unique=np.r_[True,np.diff(x)>1e-12]
            with (args.output/filename).open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["x_m",var]);w.writerows(zip(x[unique],y[unique]))
        # Figure 24(a)'s black p=3,h=100 micrometre OH reference.
        points=np.concatenate([trace(page.curves[i]["path"]) for i in [56,57,58,59,60]])
        x=(1.28+(points[:,0]-139.912)/(274.159-139.912)*.14)*.01
        y=(201.513-points[:,1])/(201.513-67.202)*.01
        order=np.argsort(x);x,y=x[order],y[order]; unique=np.r_[True,np.diff(x)>1e-12]
        with (args.output/"fig24a_OH_reference.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["x_m","Y_OH"]);w.writerows(zip(x[unique],y[unique]))
        # Filled circles are DG at 50% Ar. Open circles are not included.
        speed=[]
        for index in [496,497,498]:
            c=page.curves[index]
            if not c["fill"] or c["stroke"]:raise ValueError("Expected a filled DG symbol")
            x=.5*(c["x0"]+c["x1"]); y=.5*(c["top"]+c["bottom"])
            speed.append({"phi":round(2*(x-225.594)/(359.841-225.594),1),
                          "speed_m_per_s":4*(620.287-y)/(620.287-485.976)})
        metadata={"source":"Lv & Ihme, JCP 270 (2014), 105-137",
                  "doi":"10.1016/j.jcp.2014.03.029","pdf_page":26,"printed_page":130,
                  "source_pdf_sha256":hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                  "method":"PDF vector path coordinates mapped using published linear axes; visually verified",
                  "reference_type":"published DG lines and filled symbols only",
                  "argon_mole_fraction":.5,"degree":3,"h_m":.0001,
                  "flame_speed_fig25c":speed,"speed_digitization_uncertainty_m_per_s":.01,
                  "profile_digitization_uncertainty_K":10,
                  "profile_note":"Figure extraction is approximate published-plot data, not author raw arrays. Horizontal profiles are aligned by T=400 K where that variable exists.",
                  "fig25b_warning":"Caption/axis labels identify HO2. Its percent-level burned-gas plateau resembles OH, but that interpretation is unconfirmed. Preserve the printed label; exclude this curve from automatic pass/fail and do not silently substitute OH."}
        (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
        print(json.dumps(metadata,indent=2))


if __name__=="__main__":main()
