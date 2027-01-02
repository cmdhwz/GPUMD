"""Automated verification for pre-equilibration acceleration:
1. pre_equilibrate_nemd.py init + ensemble heat_profile lan (fixed atoms + Kapitza jump)
2. Accept resolved fits and reject unstable or unphysical pilot data.
3. Check state continuity at the LAN to CSVR and CSVR to heat_lan transitions.
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np

exe = Path(sys.argv[1]).resolve()
model = Path(sys.argv[2]).resolve()
tool = Path(__file__).resolve().parents[2] / "tools" / "pre_equilibrate_nemd.py"
py = sys.executable

a = 5.66
n = 4
nz = 32
Lz = nz * a
z_if = 0.5 * Lz


def make_bar(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    shutil.copy(model, p / "nep.txt")
    xyz = []
    for k in range(nz):
        for x, y, z in [(0, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5)]:
            for i in range(n):
                for j in range(n):
                    for s in [0, 0.25]:
                        el = "As" if s else ("Al" if k < nz // 2 else "Ga")
                        if k in (0, nz - 1):
                            g = 3  # fixed
                        elif k in (1, 2):
                            g = 1  # hot bath
                        elif k in (nz - 3, nz - 2):
                            g = 2  # cold bath
                        else:
                            g = 0
                        xyz.append(f"{el} {(i+x+s)*a:.8f} {(j+y+s)*a:.8f} {(k+z+s+0.125)*a:.8f} {g} {int(k>=nz//2)}")
    (p / "model.xyz").write_text(
        f"{len(xyz)}\nLattice=\"{n*a} 0 0 0 {n*a} 0 0 0 {Lz}\" pbc=\"T T F\" "
        f"Properties=species:S:1:pos:R:3:group:I:2\n" + "\n".join(xyz) + "\n"
    )
    (p / "geometry.in").write_text(
        f"axis z\nbin_width_A {a}\ninterfaces 1 {z_if}\nmaterial_group 1\nbath_groups 0 1 2\n"
    )


def run_gpumd(p: Path, script: str):
    (p / "run.in").write_text(script)
    r = subprocess.run([str(exe)], cwd=p, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (p / "log").write_text(r.stdout)
    assert r.returncode == 0, r.stdout[-1200:]


def parse_profile(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append([float(x) for x in line.split()])
    arr = np.array(rows, dtype=np.float64)
    bins = np.unique(arr[:, 3].astype(int))
    z_c = np.array([arr[arr[:, 3] == b, 6].mean() for b in bins])
    values = [arr[(arr[:, 3] == b) & np.isfinite(arr[:, 13]), 13] for b in bins]
    T = np.array([v.mean() if v.size else np.nan for v in values])
    return z_c, T


def synthetic_checks(root):
    p = root / "synthetic_pre_eq"
    p.mkdir(exist_ok=True)
    prefix = p / "flux"
    Path(f"{prefix}_meta.json").write_text(json.dumps({"edges_A": [1, 3, 5, 7, 9, 11], "dt_fs": 1}))
    np.arange(1, 101, dtype="int64").tofile(f"{prefix}_steps.bin")
    def flux(values):
        data = np.zeros((100, 5, 2))
        data[:, :, 0] = np.asarray(values)[:, None]
        data.tofile(f"{prefix}.bin")
    def check():
        return subprocess.run([py, str(tool), "check", "--flux-prefix", str(prefix)], capture_output=True, text=True)
    flux(np.ones(100))
    good = check()
    assert good.returncode == 0 and "FLUX_ONLY_STEADY" in good.stdout, good.stdout
    for values in (np.zeros(100), np.arange(100, dtype=float)):
        flux(values)
        bad = check()
        assert bad.returncode == 1 and "NOT_STEADY" in bad.stdout, bad.stdout
    flux(np.ones(100))
    profile = p / "profile.out"
    def write_profile(bad=False, no_jump=False):
        rows = []
        for step in range(10, 101, 10):
            for b in range(12):
                z = b + 0.5
                temperature = (350 if b < 6 or no_jump else 325) + (2 if bad and b >= 6 else -2) * z
                rows.append([step, 1000000 + step / 1000, 1000000 + (step - 9) / 1000, b, b, b + 1, z,
                             int(b >= 6), 1 if b == 0 else 2 if b == 11 else 0,
                             int(b in (5, 6)), 1, 1, 1, temperature, 3, 10, 10,
                             -step / 10, step / 10])
        np.savetxt(profile, rows, header="axis z\npbc 1 1 0\ncross_section_A2 1602176.634")
    command = [py, str(tool), "update", "--profile", str(profile), "--flux-prefix", str(prefix),
               "--z-lo", "0", "--z-hi", "12", "--z-if", "6", "--T-hot", "350",
               "--T-cold", "250", "--out", str(p / "result.in")]
    write_profile()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    full = subprocess.run([py, str(tool), "check", "--flux-prefix", str(prefix), "--profile", str(profile)], capture_output=True, text=True)
    assert full.returncode == 0 and "STATUS: STEADY" in full.stdout, full.stdout + full.stderr
    for value in (-1, 2):
        flux(np.full(100, value))
        full = subprocess.run([py, str(tool), "check", "--flux-prefix", str(prefix), "--profile", str(profile)], capture_output=True, text=True)
        assert full.returncode == 1 and "NOT_STEADY" in full.stdout, full.stdout
    flux(np.ones(100))
    data = np.fromfile(f"{prefix}.bin").reshape(100, 5, 2)
    data[:, 0, 0] = 3
    data.tofile(f"{prefix}.bin")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "spatially incompatible" in result.stdout, result.stdout
    flux(np.ones(100))
    stress = p / "bad_stress.out"
    stress.write_text("1 2\n")
    result = subprocess.run([py, str(tool), "check", "--flux-prefix", str(prefix), "--stress", str(stress)], capture_output=True, text=True)
    assert result.returncode == 1 and "malformed stress" in result.stdout, result.stdout
    result = subprocess.run([py, str(tool), "init", "--z-lo", "0", "--z-if", "0", "--z-hi", "1", "--T-hot", "350", "--T-cold", "250"], capture_output=True, text=True)
    assert result.returncode == 1 and "invalid geometry" in result.stdout, result.stdout
    write_profile(bad=True)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "invalid or unresolved" in result.stdout, result.stdout
    write_profile(no_jump=True)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "invalid or unresolved" in result.stdout, result.stdout
    full = subprocess.run([py, str(tool), "check", "--flux-prefix", str(prefix), "--profile", str(profile)], capture_output=True, text=True)
    assert full.returncode == 1 and "NOT_STEADY" in full.stdout, full.stdout


def check_boundary(before, after):
    def read(path):
        lines = path.read_text().splitlines()
        count = int(lines[-(int(lines[0]) + 2)])
        return np.array([[float(x) for x in line.split()[1:16]] for line in lines[-count:]])
    a0, a1 = read(before), read(after)
    displacement = a1[:, :3] - a0[:, :3]
    displacement[:, :2] -= np.rint(displacement[:, :2] / (n * a)) * (n * a)
    assert np.max(np.abs(displacement)) < 0.2
    v0, v1 = a0[:, 3:6], a1[:, 3:6]
    shuffled = v0[np.random.default_rng(42).permutation(len(v0))]
    assert np.linalg.norm(v1 - v0) < np.linalg.norm(shuffled - v0)
    # Per-atom virial heat-current contributions, before summing spatial bins.
    j0 = np.sum(a0[:, 12:15] * v0, axis=1)
    j1 = np.sum(a1[:, 12:15] * v1, axis=1)
    j_random = np.sum(a0[:, 12:15] * shuffled, axis=1)
    assert np.linalg.norm(j1 - j0) < np.linalg.norm(j_random - j0)


def main():
    root = Path.cwd()
    synthetic_checks(root)

    # --- Test 1: init + pre-strain + heat_profile lan ---
    d1 = root / "test1_lan"
    make_bar(d1)
    subprocess.run([
        py, str(tool), "init",
        "--z-lo", f"{a:.4f}", "--z-hi", f"{(nz-1)*a:.4f}", "--z-if", f"{z_if:.4f}",
        "--T-hot", "360", "--T-cold", "240",
        "--kappa-left", "60", "--kappa-right", "45", "--G-int", "0.35",
        "--bins", "24", "--out", str(d1 / "profile_T.in"),
        "--src-xyz", str(d1 / "model.xyz"), "--dst-xyz", str(d1 / "model_prestrained.xyz"),
    ], check=True)
    orig_lines = (d1 / "model.xyz").read_text().splitlines()
    pre_lines = (d1 / "model_prestrained.xyz").read_text().splitlines()
    assert len(orig_lines) == len(pre_lines)
    assert len(pre_lines[2].split()) == 6, "group columns must be preserved"
    shutil.copy(d1 / "model_prestrained.xyz", d1 / "model.xyz")

    run_gpumd(d1, (
        "potential nep.txt\n"
        "time_step 2\n"
        "fix 3\n"
        "interface_geometry geometry.in geo\n"
        "compute_interface_profile 25 20 yes profile.out\n"
        "ensemble heat_profile lan 50 file profile_T.in seed 112 init_vel 1\n"
        "dump_xyz 2500 end.xyz velocity precision double\n"
        "dump_thermo 2500\n"
        "run 5000\n"
    ))
    z_c, T = parse_profile(d1 / "profile.out")
    left_T = np.nanmean(T[(z_c > 25) & (z_c < z_if - 5)])
    right_T = np.nanmean(T[(z_c > z_if + 5) & (z_c < Lz - 25)])
    print(f"[Test 1] heat_profile lan: left_T={left_T:.1f} K, right_T={right_T:.1f} K (expected left > right)")
    assert left_T > right_T + 20.0, f"Expected strong gradient, got {left_T:.1f} vs {right_T:.1f}"

    # Verify fixed atoms did not move
    end_lines = (d1 / "end.xyz").read_text().splitlines()
    n_atoms = int(orig_lines[0])
    last_frame = end_lines[-n_atoms:]
    max_fixed_disp = 0.0
    max_fixed_speed = 0.0
    for l0, l1 in zip(pre_lines[2:], last_frame):
        p0 = l0.split()
        if int(p0[4]) == 3:
            c0 = np.array([float(p0[1]), float(p0[2]), float(p0[3])])
            c1 = np.array([float(x) for x in l1.split()[1:4]])
            max_fixed_disp = max(max_fixed_disp, float(np.max(np.abs(c1 - c0))))
            max_fixed_speed = max(max_fixed_speed, max(abs(float(x)) for x in l1.split()[4:7]))
    print(f"[Test 1] max fixed atom displacement: {max_fixed_disp:.3e} A")
    assert max_fixed_disp < 1e-12
    assert max_fixed_speed < 1e-12
    thermo = np.loadtxt(d1 / "thermo.out", comments="#", ndmin=2)
    assert np.all(np.isfinite(thermo[:, :3])) and np.all(np.abs(thermo[:, :3]) > 0)

    # --- Test 2: pilot heat_lan + update + heat_profile csvr (flux preservation) ---
    d2 = root / "test2_csvr"
    make_bar(d2)
    run_gpumd(d2, (
        "potential nep.txt\n"
        "velocity 300 seed 112\n"
        "time_step 2\n"
        "fix 3\n"
        "interface_geometry geometry.in geo\n"
        "compute_interface_profile 25 20 yes profile.out\n"
        "compute_local_flux_series 10 4 30 150\n"
        "ensemble heat_lan 300 100 60 1 2\n"
        "run 5000\n"
    ))
    update = subprocess.run([
        py, str(tool), "update",
        "--profile", str(d2 / "profile.out"),
        "--flux-prefix", str(d2 / "local_flux_series"),
        "--z-lo", f"{3*a:.4f}", "--z-hi", f"{(nz-3)*a:.4f}", "--z-if", f"{z_if:.4f}",
        "--T-hot", "360", "--T-cold", "240", "--bins", "24",
        "--out", str(d2 / "profile_T_next.in"),
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if update.returncode:
        assert update.returncode == 1 and any(message in update.stdout for message in (
            "insufficient", "fewer than", "unresolved", "nonpositive", "invalid", "need at least")), update.stdout
        print("[Test 2] noisy pilot rejected:", update.stdout.strip())
    chk = subprocess.run([
        py, str(tool), "check", "--flux-prefix", str(d2 / "local_flux_series"), "--profile", str(d2 / "profile.out"), "--tol", "0.2"
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("[Test 2] check output:", chk.stdout.strip().replace("\n", " | "))
    assert chk.returncode in (0, 1), chk.stdout
    assert ("STATUS: STEADY" in chk.stdout) if chk.returncode == 0 else ("STATUS: NOT_STEADY" in chk.stdout)

    # Exercise three stages in one process; profile comes from the deterministic init.
    d2c = root / "test2_csvr_run"
    make_bar(d2c)
    shutil.copy(d1 / "profile_T.in", d2c / "profile_T_next.in")
    run_gpumd(d2c, (
        "potential nep.txt\n"
        "time_step 2\n"
        "fix 3\n"
        "ensemble heat_profile lan 50 file profile_T_next.in seed 112 init_vel 1\n"
        "dump_xyz 1000 lan_end.xyz velocity virial precision double\n"
        "run 1000\n"
        "fix 3\n"
        "ensemble heat_profile csvr 100 file profile_T_next.in seed 113 init_vel 0\n"
        "dump_xyz 1 csvr_start.xyz velocity virial precision double\n"
        "run 1\n"
        "fix 3\n"
        "ensemble heat_profile csvr 100 file profile_T_next.in seed 113 init_vel 0\n"
        "dump_xyz 999 csvr_end.xyz velocity virial precision double\n"
        "run 999\n"
        "fix 3\n"
        "ensemble heat_lan 300 100 60 1 2\n"
        "dump_xyz 1 heat_start.xyz velocity virial precision double\n"
        "run 1\n"
        "fix 3\n"
        "interface_geometry geometry.in geo\n"
        "ensemble heat_lan 300 100 60 1 2\n"
        "compute_interface_profile 25 20 yes profile.out\n"
        "run 1000\n"
    ))
    check_boundary(d2c / "lan_end.xyz", d2c / "csvr_start.xyz")
    check_boundary(d2c / "csvr_end.xyz", d2c / "heat_start.xyz")
    z_c2, T2 = parse_profile(d2c / "profile.out")
    l2 = np.nanmean(T2[(z_c2 > 25) & (z_c2 < z_if - 5)])
    r2 = np.nanmean(T2[(z_c2 > z_if + 5) & (z_c2 < Lz - 25)])
    print(f"[Test 2] heat_lan after CSVR: left_T={l2:.1f} K, right_T={r2:.1f} K")
    assert np.isfinite(l2) and np.isfinite(r2)

    print("ALL_PRE_EQ_TESTS_PASSED")


if __name__ == "__main__":
    main()
