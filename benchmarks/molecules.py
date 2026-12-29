"""Create Cartesian search fragments from isolated-molecule conformers."""

from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

EX = Path(__file__).resolve().parents[1] / "examples/structure"

# Same heavy-atom connectivity as CID 2756, represented in the
# N-cyanoguanidine tautomer, and a para-substituted diphenylacetylene.
MOLECULES = {
    "cimetidine": "Cc1[nH]cnc1CSCCNC(=NC#N)NC",
    "rod": "CN(C)c1ccc(C#Cc2ccc(C(=O)OC)cc2)cc1",
}


def generate(name, smiles, out):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    param = AllChem.ETKDGv3()
    param.randomSeed = 743
    param.numThreads = 1
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=64, params=param)
    scores = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
    energy, idx = min((e, i) for i, (status, e) in zip(ids, scores) if status == 0)
    model = Chem.RemoveHs(mol)
    xyz = model.GetConformer(idx).GetPositions()
    rows = [str(model.GetNumAtoms()), smiles + " MMFF94 isolated conformer"]
    for atom, pos in zip(model.GetAtoms(), xyz):
        rows.append(atom.GetSymbol() + " " + " ".join(f"{x:.10f}" for x in pos))
    (out / f"{name}.xyz").write_text("\n".join(rows) + "\n")
    edges = [[b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1] for b in model.GetBonds()]
    print(name, smiles, rdMolDescriptors.CalcMolFormula(model), energy, edges)
    for atom in model.GetAtoms():
        print(atom.GetIdx() + 1, atom.GetSymbol(), [a.GetIdx() + 1 for a in atom.GetNeighbors()])
    return edges


if __name__ == "__main__":
    for name, smiles in MOLECULES.items():
        generate(name, smiles, EX)
