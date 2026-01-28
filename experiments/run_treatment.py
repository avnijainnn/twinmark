# experiments/run_treatment.py (concept)
import torch
from models import GNN_Teacher, MLP_Student
# load trained models
teacher = GNN_Teacher(...)
teacher.load_state_dict(torch.load("experiments/teacher.pth"))
student = MLP_Student(...)
student.load_state_dict(torch.load("experiments/student.pth"))

def run_simulation(mode="teacher"):
    # start TwinMarket simulation (import simulation.run or call main loop)
    # at each timestep t:
    #  1) build graph snapshot G_t from recommender exposures
    #  2) compute node features X_t for model input
    #  3) if mode == "teacher": preds = teacher(X_t, edge_index)
    #     else: preds = student(X_t)
    #  4) for each agent i: set agent.belief = combine(agent.belief, preds[i], weight=beta)
    #  5) continue simulation (trading etc)
    pass
