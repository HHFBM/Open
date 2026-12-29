"""Rebuild the mathematical certificates without a network or external packages."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent
CHECKS = ("compat", "branch", "fixedtime", "pilotclock", "deadline", "envelope", "trigger", "robust", "matched",
          "transfer", "increment", "gridrobust", "even", "compile", "complement", "clock", "phase", "interior", "mix", "cache", "frontier", "twobatch", "joint",
          "blocks", "timing", "blind", "paid")


def verify(name, result):
    if name=="paid":
        return (result["trees"]==722 and len(result["rows"])==9
                and result["rows"][6]["full"]["saving_pct"][0]>65
                and result["threshold"]["untrusted"]["saving_pct"][1]<1e-14
                and result["threshold"]["aux_share_lower_bound"]>0.65)
    if name=="blocks":
        return ([x["H"] for x in result]==list(range(3,11))
                and all(x["k1"]["size"]==2*x["H"] for x in result)
                and all(x["all"]["size"]==2**x["H"] for x in result)
                and result[-1]["k2"]["size"]==92
                and result[-1]["k2"]["one"]["maxSavingVsOne"]<0.00072
                and result[-1]["k1"]["one"]["maxSavingVsOne"]<0.0055)
    if name=="timing":
        return "715 finite laws, 148 unmatched calendars" in result["stdout"]
    if name=="blind":
        return "Relative losses 0.49073" in result["stdout"] and "240 discordances" in result["stdout"]
    checks = result.get("checks", []) if isinstance(result, dict) else []
    if name == "joint":
        return (len(result)==8 and result[-1]["H"]==10
                and result[-1]["b0"]["savingFraction"][0]>0.05
                and result[-1]["b1"]["savingFraction"][1]<0.01)
    if name == "mix":
        return "ALL RATIONAL CHECKS PASSED" in result["stdout"] and "1815/4924" in result["stdout"]
    if name == "cache":
        return "ALL EXACT CHECKS PASSED" in result["stdout"] and "causal optimum 3" in result["stdout"]
    if name == "frontier":
        return (len(result["rows"])==24 and result["rows"][15]["adaptive"]["budgets"]==[6,5,4,3]
                and result["rows"][15]["calendar"]["budgets"]==[7,6,5,3])
    if name == "twobatch":
        return [v["rateTimes1e12Floor"] for v in result]==[96186620569,113872211824]
    if name == "phase":
        return (len(result["rows"])==28 and result["trees"]==1048418
                and result["rows"][2]["counts"][1]["exact"]=="704605229/797256400")
    if name == "interior":
        return "PASS interior comparison" in result["stdout"]
    if name == "clock":
        return "ALL EXACT CHECKS PASSED" in result["stdout"] and "deadline one surplus" in result["stdout"]
    if name == "compile":
        return (len(result["results"])==33 and result["exhaustiveChecks"]==92394
                and result["nominalWorstRevisions"]==[1,2,2,2,4,3,2,4,4,4,5])
    if name == "complement":
        return (len(result)==4 and result[0]["menusChecked"]==16
                and all(row["cases"][0][key]["cross"]>0 for row in result[:2] for key in ("fixed","optimized"))
                and result[2]["cases"][0]["optimized"]["cross"]<0)
    if name == "transfer":
        return len(result)==5 and all(len(case["targets"])==2 for case in result)
    if name == "increment":
        return "PASS deterministic audit." in result["stdout"]
    if name == "gridrobust":
        return "ALL EXACT CHECKS PASSED" in result["stdout"]
    if name == "even":
        return "PASS matched odd and even perturbation checks" in result["stdout"]
    if name == "trigger":
        return ([x["H"] for x in result]==list(range(4,9))
                and [x["minDates"] for x in result]==[2,2,3,4,5])
    if name == "matched":
        return result["vertices_and_centers"]==12
    if name == "robust":
        return bool(result["stdout"]) and "outside box" in result["stdout"]
    if name == "compat":
        return (len(result)==4 and result[-1]["bestCalendar"]==2
                and result[-1]["J"]==[] and len(result[-1]["conflicts"])==8)
    if name == "branch":
        return len(checks)==7 and all((x["score"]<0 if x["upper"] else x["score"]>0) for x in checks)
    if name == "fixedtime":
        return len(checks)==22 and all((x["surplus"]<0 if x["upper"] else x["surplus"]>0) for x in checks)
    if name == "pilotclock":
        return [x["certifiedUpper"] for x in result]==[True,True,True,False,False]
    if name == "deadline":
        return result["upper"][4]["passed"] and result["lower"][5]["passed"]
    if name == "envelope":
        return result["sharp_erasure_instances"]==115 and result["bounds"][2]["sufficient_lock_deadline"]==65
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true",help="Check small horizons only")
    args=parser.parse_args()
    if sys.flags.optimize:
        raise SystemExit("Run Python without optimization so all assertions are active.")
    node=shutil.which("node")
    if not node:
        raise SystemExit("Node.js is required.")
    tag=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    work=BASE/"runs"/tag
    work.mkdir(parents=True)
    info={"utc":tag,"python":sys.version.split()[0],"node":subprocess.check_output(
          [node, "--version"],text=True).strip(),"checked":{}}
    for name in CHECKS[:1] if args.quick else CHECKS:
        ext="py" if name in ("envelope","matched","robust","increment","gridrobust","even","clock","interior","mix","cache","timing","blind","paid") else "cjs"
        src=BASE/"checks"/f"check_{name}.{ext}"
        dest=work/src.name
        shutil.copyfile(src,dest)
        if name=="blocks":
            helper=BASE/"checks"/"check_joint.cjs"
            if sha256(helper.read_bytes()).hexdigest()!=info["checked"]["joint"]["input_sha256"]:
                raise SystemExit("Unexpected change to joint helper during run")
        cmd=[sys.executable,"-B",dest.name] if ext=="py" else [node,dest.name]
        raw=subprocess.check_output(cmd,cwd=work)
        if name in ("robust","gridrobust","even","increment","clock","interior","mix","cache","timing","blind"):
            raw=json.dumps({"stdout":raw.decode("utf-8")},indent=2).encode("utf-8")
        result=json.loads(raw)
        if not verify(name,result):
            raise SystemExit(f"Failed consistency check for {name}")
        target=work/f"{name}_certificate.json"
        target.write_bytes(raw)
        info["checked"][name]={"input_sha256":sha256(dest.read_bytes()).hexdigest(),
                               "output_sha256":sha256(raw).hexdigest()}
        (work/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
        print(f"OK {name}",flush=True)
    print("Verified run",work.relative_to(BASE))


if __name__=="__main__":
    main()
