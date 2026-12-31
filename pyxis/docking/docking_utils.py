# Code adapted from https://github.com/SeulLee05/MOOD/blob/main/scorer/docking.py

import sys
import os
import signal
from shutil import rmtree
from shutil import which
from multiprocessing import Manager
from multiprocessing import Process
from multiprocessing import Queue
import subprocess
import tempfile
from pathlib import Path
import traceback
from rdkit import Chem
from rdkit.Chem import AllChem
from pyxis.config import RECEPTOR_DIR, MORL_ROOT, QVINA
try:
    from openbabel import pybel
except ImportError:
    pybel = None

try:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
except ImportError:
    MoleculePreparation = None
    PDBQTWriterLegacy = None


class DockingVina(object):
    def __init__(self, target):
        super().__init__()

        if target == 'fa7':
            self.box_center = (10.131, 41.879, 32.097)
            self.box_size = (20.673, 20.198, 21.362)
        elif target == 'parp1':
            self.box_center = (26.413, 11.282, 27.238)
            self.box_size = (18.521, 17.479, 19.995)
        elif target == '5ht1b':
            self.box_center = (-26.602, 5.277, 17.898)
            self.box_size = (22.5, 22.5, 22.5)
        elif target == 'jak2':
            self.box_center = (114.758, 65.496, 11.345)
            self.box_size = (19.033, 17.929, 20.283)
        elif target == 'braf':
            self.box_center = (84.194, 6.949, -7.081)
            self.box_size = (22.032, 19.211, 14.106)
        elif target == 'tyk2_allosteric':
            self.box_center = (14.352, -3.338, 28.870)
            self.box_size = (22.5, 22.5, 22.5)

        self.protein = target
        self.vina_program = str(QVINA)
        self.receptor_file = str(RECEPTOR_DIR / f"{target}.pdbqt")
        self.exhaustiveness = 1
        self.seed = 42
        self.num_sub_proc = 1
        self.num_cpu_dock = 5
        self.num_modes = 10
        self.timeout_gen3d = 30
        self.timeout_dock = 100
        self.verbose_errors = False

        scratch = MORL_ROOT / "outputs" / "docking_tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="tmp_", dir=str(scratch))
        print(f'Docking tmp dir: {tmp_dir}')
        self.temp_dir = tmp_dir

    @staticmethod
    def run_with_timeout(command, timeout):
        """Run a subprocess and kill its whole process group on timeout."""

        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            start_new_session=True,
        )
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.communicate(timeout=3)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            raise subprocess.TimeoutExpired(command, timeout, output=exc.output) from exc

        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, command, output=stdout)
        return stdout

    def gen_3d(self, smi, ligand_mol_file):
        """
            generate initial 3d conformation from SMILES
            input :
                SMILES string
                ligand_mol_file (output file)
        """
        if which("obabel") is not None:
            run_line = 'obabel -:%s --gen3D -O %s' % (smi, ligand_mol_file)
            self.run_with_timeout(run_line.split(), self.timeout_gen3d)
            return

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        status = AllChem.EmbedMolecule(mol, params)
        if status != 0:
            status = AllChem.EmbedMolecule(mol, randomSeed=0xF00D, useRandomCoords=True)
        if status != 0:
            raise ValueError(f"RDKit 3D embedding failed: {smi}")
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass
        Chem.MolToMolFile(mol, ligand_mol_file)

    def docking(self, receptor_file, ligand_mol_file, ligand_pdbqt_file, docking_pdbqt_file):
        """
            run_docking program using subprocess
            input :
                receptor_file
                ligand_mol_file
                ligand_pdbqt_file
                docking_pdbqt_file
            output :
                affinity list for a input molecule
        """
        if pybel is not None:
            ms = list(pybel.readfile("mol", ligand_mol_file))
            m = ms[0]
            m.write("pdbqt", ligand_pdbqt_file, overwrite=True)
        elif which("obabel") is not None:
            run_line_convert = 'obabel %s -O %s' % (ligand_mol_file, ligand_pdbqt_file)
            self.run_with_timeout(run_line_convert.split(), self.timeout_gen3d)
        elif MoleculePreparation is not None and PDBQTWriterLegacy is not None:
            self.write_pdbqt_with_meeko(ligand_mol_file, ligand_pdbqt_file)
        else:
            raise ImportError("No ligand PDBQT writer found. Install openbabel/obabel or `pip install meeko`.")
        run_line = '%s --receptor %s --ligand %s --out %s' % (self.vina_program,
                                                              receptor_file, ligand_pdbqt_file, docking_pdbqt_file)
        run_line += ' --center_x %s --center_y %s --center_z %s' % (self.box_center)
        run_line += ' --size_x %s --size_y %s --size_z %s' % (self.box_size)
        run_line += ' --cpu %d' % (self.num_cpu_dock)
        run_line += ' --num_modes %d' % (self.num_modes)
        run_line += ' --exhaustiveness %d --seed %d ' % (self.exhaustiveness, self.seed)
        result = self.run_with_timeout(run_line.split(), self.timeout_dock)
        result_lines = result.split('\n')

        check_result = False
        affinity_list = list()
        for result_line in result_lines:
            if result_line.startswith('-----+'):
                check_result = True
                continue
            if not check_result:
                continue
            if result_line.startswith('Writing output'):
                break
            if result_line.startswith('Refine time'):
                break
            lis = result_line.strip().split()
            if not lis or not lis[0].isdigit():
                break
            affinity = float(lis[1])
            affinity_list += [affinity]
        return affinity_list

    def write_pdbqt_with_meeko(self, ligand_mol_file, ligand_pdbqt_file):
        mol = Chem.MolFromMolFile(ligand_mol_file, removeHs=False)
        if mol is None:
            raise ValueError(f"Could not read ligand mol file: {ligand_mol_file}")
        preparator = MoleculePreparation()
        setups = preparator.prepare(mol)
        if not setups:
            raise ValueError("Meeko failed to prepare ligand")
        pdbqt_result = PDBQTWriterLegacy.write_string(setups[0])
        if isinstance(pdbqt_result, tuple):
            pdbqt_string = pdbqt_result[0]
            ok = pdbqt_result[1] if len(pdbqt_result) > 1 else True
            err = pdbqt_result[2] if len(pdbqt_result) > 2 else ""
            if not ok:
                raise ValueError(f"Meeko PDBQT writing failed: {err}")
        else:
            pdbqt_string = pdbqt_result
        with open(ligand_pdbqt_file, "w") as f:
            f.write(pdbqt_string)
        self.sanitize_pdbqt_atom_types(ligand_pdbqt_file)

    @staticmethod
    def sanitize_pdbqt_atom_types(pdbqt_file):
        """Map Meeko extended atom types to qvina02-compatible atom types."""

        allowed = {"H", "HD", "HS", "C", "A", "N", "NA", "NS", "OA", "OS", "F", "Mg", "MG",
                   "P", "SA", "S", "Cl", "CL", "Ca", "CA", "Mn", "MN", "Fe", "FE", "Zn",
                   "ZN", "Br", "BR", "I"}

        def map_atom_type(atom_type):
            if atom_type in allowed:
                return atom_type
            atom_type = atom_type.strip()
            if atom_type.endswith("0") and len(atom_type) > 1:
                stripped = atom_type.rstrip("0123456789")
                if stripped in allowed:
                    return stripped
                if stripped:
                    atom_type = stripped
            if atom_type.startswith("Cl"):
                return "Cl"
            if atom_type.startswith("Br"):
                return "Br"
            if atom_type.startswith("G"):
                return "C"
            if atom_type.startswith("C"):
                return "C"
            if atom_type.startswith("N"):
                return "N"
            if atom_type.startswith("O"):
                return "OA"
            if atom_type.startswith("S"):
                return "S"
            if atom_type.startswith("P"):
                return "P"
            if atom_type.startswith("H"):
                return "HD"
            if atom_type.startswith("F"):
                return "F"
            if atom_type.startswith("I"):
                return "I"
            return atom_type

        with open(pdbqt_file) as f:
            lines = f.readlines()

        fixed_lines = []
        changed = False
        for line in lines:
            if line.startswith(("ATOM", "HETATM")):
                body = line.rstrip("\n")
                parts = body.rsplit(None, 1)
                if len(parts) == 2:
                    mapped = map_atom_type(parts[1])
                    if mapped != parts[1]:
                        line = parts[0] + " " + mapped + "\n"
                        changed = True
            fixed_lines.append(line)

        if changed:
            with open(pdbqt_file, "w") as f:
                f.writelines(fixed_lines)

    def creator(self, q, data, num_sub_proc):
        """
            put data to queue
            input: queue
                data = [(idx1,smi1), (idx2,smi2), ...]
                num_sub_proc (for end signal)
        """
        for d in data:
            idx = d[0]
            dd = d[1]
            q.put((idx, dd))

        for i in range(0, num_sub_proc):
            q.put('DONE')

    def docking_subprocess(self, q, return_dict, sub_id=0):
        """
            generate subprocess for docking
            input
                q (queue)
                return_dict
                sub_id: subprocess index for temp file
        """
        while True:
            qqq = q.get()
            if qqq == 'DONE':
                break
            (idx, smi) = qqq
            return_dict[idx] = self.predict_one(smi, sub_id)

    def predict_one(self, smi, sub_id=0):
        receptor_file = self.receptor_file
        ligand_mol_file = '%s/ligand_%s.mol' % (self.temp_dir, sub_id)
        ligand_pdbqt_file = '%s/ligand_%s.pdbqt' % (self.temp_dir, sub_id)
        docking_pdbqt_file = '%s/dock_%s.pdbqt' % (self.temp_dir, sub_id)
        try:
            self.gen_3d(smi, ligand_mol_file)
        except Exception as e:
            if self.verbose_errors:
                print(e, flush=True)
                print("gen_3d unexpected error:", sys.exc_info(), flush=True)
                print("smiles: ", smi, flush=True)
            return 1.0
        try:
            affinity_list = self.docking(receptor_file, ligand_mol_file,
                                         ligand_pdbqt_file, docking_pdbqt_file)
        except Exception as e:
            if self.verbose_errors:
                print(e, flush=True)
                print("docking unexpected error:", sys.exc_info(), flush=True)
                if isinstance(e, subprocess.CalledProcessError):
                    print("qvina output:", e.output, flush=True)
                print("smiles: ", smi, flush=True)
            if os.environ.get("QVINA_DEBUG_TRACEBACK") == "1":
                traceback.print_exc()
            if os.environ.get("QVINA_KEEP_FAILED") == "1":
                failed_dir = os.path.join(self.temp_dir, "failed")
                os.makedirs(failed_dir, exist_ok=True)
                for path in [ligand_mol_file, ligand_pdbqt_file, docking_pdbqt_file]:
                    if os.path.exists(path):
                        subprocess.call(["cp", path, failed_dir])
            return 1.0
        if len(affinity_list) == 0:
            affinity_list.append(1.0)
        return affinity_list[0]

    def predict(self, smiles_list):
        """
            input SMILES list
            output affinity list corresponding to the SMILES list
            if docking is fail, docking score is 99.9
        """
        if len(smiles_list) == 1 and self.num_sub_proc <= 1:
            return [self.predict_one(smiles_list[0], sub_id=0)]

        data = list(enumerate(smiles_list))
        q1 = Queue()
        manager = Manager()
        return_dict = manager.dict()
        proc_master = Process(target=self.creator,
                              args=(q1, data, self.num_sub_proc))
        proc_master.start()

        procs = []
        for sub_id in range(0, self.num_sub_proc):
            proc = Process(target=self.docking_subprocess,
                           args=(q1, return_dict, sub_id))
            procs.append(proc)
            proc.start()

        q1.close()
        q1.join_thread()
        proc_master.join()
        for proc in procs:
            proc.join()
        keys = sorted(return_dict.keys())
        affinity_list = list()
        for key in keys:
            affinity = return_dict[key]
            affinity_list += [affinity]
        return affinity_list

    def __del__(self):
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            rmtree(self.temp_dir)
            print(f'{self.temp_dir} removed')
