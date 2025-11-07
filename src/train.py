import csv
import nni
import time
import json
import argparse
import warnings
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from utils import *
from models import *
from dataloader import *
from train_and_eval import *

# TO RUN CODE
# python train.py --dataset cora --teacher GCN --student MLP --exp_setting 0 --ablation_mode 0 --data_mode 8 --save_mode 0 --seed 42
# python train.py --data_mode 8
# These both giving same result => other parameters have no effect it seems

warnings.filterwarnings("ignore", category=Warning)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    # print(param)

    g, labels, idx_train, idx_val, idx_test, sens_idx, sens = load_data(param['dataset'], seed=param['seed'])
    # g, labels, idx_train, idx_val, idx_test = load_data(param['dataset'], seed=param['seed'])
    feats = g.ndata["feat"].to(device)
    labels = labels.to(device)
    param['feat_dim'] = g.ndata["feat"].shape[1]
    param['label_dim'] = labels.int().max().item() + 1

    if param['exp_setting'] == "tran":
        output_dir = Path.cwd().joinpath("../outputs", "transductive", param['dataset'], f"{param['teacher']}_{param['student']}", f"seed_{param['seed']}")
        indices = (idx_train, idx_val, idx_test)
    elif param['exp_setting'] == "ind":
        output_dir = Path.cwd().joinpath("../outputs", "inductive", param['dataset'], f"{param['teacher']}_{param['student']}", f"seed_{param['seed']}")
        indices = graph_split(idx_train, idx_val, idx_test, labels, param)
    else:
        raise ValueError(f"Unknown experiment setting! {param['exp_setting']}")
    check_writable(output_dir, overwrite=False)


    criterion_l = torch.nn.NLLLoss()
    criterion_t = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    evaluator = get_auc_evaluator(param["dataset"])


    if param['ablation_mode'] == 0:

        model_t = Model(param, model_type='teacher').to(device)
        optimizer_t = optim.Adam(model_t.parameters(), lr=float(1e-2), weight_decay=float(param["weight_decay"]))
        out_t, _, test_teacher, _, _ ,counterfactual_fairness_t, robustness_score_t,parity_t, equality_t= train_teacher(param, model_t, g, feats, labels, indices, criterion_l, evaluator, optimizer_t,sens_idx,sens)
        # out_t, _, test_teacher, _, _ = train_teacher(param, model_t, g, feats, labels, indices, criterion_l, evaluator, optimizer_t)

        KD_model = Com_KD_Prob(param)
        if param['exp_setting'] == 'tran':
            KD_model.initialization(model_t, g, feats)
        else:
            KD_model.initialization(model_t, g.subgraph(indices[3]), feats[indices[3]])

        model_s = Model(param, model_type='student').to(device)
        optimizer_s = optim.Adam(model_s.parameters(), lr=float(param["learning_rate"]), weight_decay=float(param["weight_decay"]))
        _, test_acc, test_val, test_best, _,counterfactual_fairness_s, robustness_score_s,parity_s, equality_s = train_student(param, model_s, g, feats, labels, out_t, indices, criterion_l, criterion_t, evaluator, optimizer_s, KD_model,sens_idx,sens) 
        # _, test_acc, test_val, test_best, _ = train_student(param, model_s, g, feats, labels, out_t, indices, criterion_l, criterion_t, evaluator, optimizer_s, KD_model) 

        return test_teacher, test_acc, test_val, test_best, counterfactual_fairness_t, robustness_score_t,parity_t, equality_t, counterfactual_fairness_s, robustness_score_s,parity_s, equality_s


    elif param['ablation_mode'] == 1:

        model_t = Model(param, model_type='teacher').to(device)
        optimizer_t = optim.Adam(model_t.parameters(), lr=float(1e-2), weight_decay=float(param["weight_decay"]))
        out_t, test_acc, test_val, test_best, state_t = train_teacher(param, model_t, g, feats, labels, indices, criterion_l, evaluator, optimizer_t)

        np.savez(output_dir.joinpath("out_teacher"), out_t.detach().cpu().numpy())
        torch.save(state_t, output_dir.joinpath("model_teacher"))

        return test_val, test_acc, test_val, test_best


    elif param['ablation_mode'] == 2:

        out_t = load_out_t(output_dir).to(device)
        model_t = Model(param, model_type='teacher').to(device)
        state_t = torch.load(output_dir.joinpath("model_teacher"))
        model_t.load_state_dict(state_t)

        KD_model = Com_KD_Prob(param)
        if param['exp_setting'] == 'tran':
            KD_model.initialization(model_t, g, feats)
            test_teacher = evaluator(out_t[indices[2]].log_softmax(dim=1), labels[indices[2]])
        else:
            KD_model.initialization(model_t, g.subgraph(indices[3]), feats[indices[3]])
            test_teacher = evaluator(out_t[indices[4]].log_softmax(dim=1), labels[indices[4]])
        
        model_s = Model(param, model_type='student').to(device)
        optimizer_s = optim.Adam(model_s.parameters(), lr=float(param["learning_rate"]), weight_decay=float(param["weight_decay"]))
        out_s, test_acc, test_val, test_best, state_s = train_student(param, model_s, g, feats, labels, out_t, indices, criterion_l, criterion_t, evaluator, optimizer_s, KD_model)  

        np.savez(output_dir.joinpath("out_student"), out_s.detach().cpu().numpy())
        torch.save(state_s, output_dir.joinpath("model_student"))

        return test_teacher, test_acc, test_val, test_best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch DGL implementation")
    parser.add_argument("--dataset", type=str, default="income")
    parser.add_argument("--teacher", type=str, default="GCN")
    # parser.add_argument("--teacher", type=str, default="GAT")
    parser.add_argument("--student", type=str, default="MLP")
    parser.add_argument("--exp_setting", type=int, default=0)
    parser.add_argument("--split_rate", type=float, default=0.1)

    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout_t", type=float, default=0.8)
    parser.add_argument("--dropout_s", type=float, default=0.6)

    parser.add_argument("--lamb", type=float,default=0.0)
    parser.add_argument("--tau", type=float,default=1.0)
    parser.add_argument("--init_power", type=float,default=1.0)
    parser.add_argument("--momentum", type=float,default=0.9)
    parser.add_argument("--bins_num", type=float,default=50)

    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--max_epoch", type=int, default=500)
    
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_mode", type=int, default=0)
    parser.add_argument("--data_mode", type=int, default=8)
    parser.add_argument("--ablation_mode", type=int, default=0)


    args = parser.parse_args()
    param = args.__dict__
    # DATASET CREDIT YAHA TAK
    # print(param)
    param.update(nni.get_next_parameter())

    if param['data_mode'] == 0:
        param['dataset'] = 'cora'
    if param['data_mode'] == 1:
        param['dataset'] = 'citeseer'
    if param['data_mode'] == 2:
        param['dataset'] = 'pubmed'
    if param['data_mode'] == 3:
        param['dataset'] = 'coauthor-cs'
    if param['data_mode'] == 4:
        param['dataset'] = 'coauthor-phy'
    if param['data_mode'] == 5:
        param['dataset'] = 'amazon-photo'
    if param['data_mode'] == 6:
        param['dataset'] = 'amazon-com'
    if param['data_mode'] == 7:
        param['dataset'] = 'ogbn-arxiv'
    if param['data_mode'] == 8:  
        param['dataset'] = 'credit'
    if param['data_mode'] == 9:
        param['dataset'] = 'income'    
      

    if param['data_mode'] == 7:
        param['norm_type'] = 'batch'
    else:
        param['norm_type'] = 'none'
    if param['exp_setting'] == 0:
        param['exp_setting'] = 'tran'
    else:
        param['exp_setting'] = 'ind'


    if os.path.exists("../param/best_parameters.json"):
        param = json.loads(open("../param/best_parameters.json", 'r').read())[param['dataset']][param['exp_setting']][param['teacher']]
    
    if param['save_mode'] == 0:
        set_seed(param['seed'])
        
        # print(param)
        
        # Unpack all scores for teacher and student
        test_teacher, test_acc, test_val, test_best, \
        counterfactual_fairness_t, robustness_score_t, parity_t, equality_t, \
        counterfactual_fairness_s, robustness_score_s, parity_s, equality_s = main()
    
        # Save results to file
        results_str = (
            f"Test Teacher: {test_teacher:.4f}\n"
            f"Test Val: {test_val:.4f}\n"
            f"Teacher - Counterfactual Fairness: {counterfactual_fairness_t:.4f}\n"
            f"Teacher - Robustness: {robustness_score_t:.4f}\n"
            f"Teacher - Parity: {parity_t:.4f}\n"
            f"Teacher - Equality: {equality_t:.4f}\n"
            f"Student - Counterfactual Fairness: {counterfactual_fairness_s:.4f}\n"
            f"Student - Robustness: {robustness_score_s:.4f}\n"
            f"Student - Parity: {parity_s:.4f}\n"
            f"Student - Equality: {equality_s:.4f}\n"
        )
    
        with open("experiment_results.txt", "a+") as f:
            f.write(results_str + "\n")
    
        # Print results
        print(results_str, flush=True)
        
        # Report final result
        nni.report_final_result(test_val)
    
    else:
        # print(param)
        # Lists to store results over multiple runs
        test_acc_list = []
        test_val_list = []
        test_best_list = []
        test_teacher_list = []
    
        counterfactual_fairness_t_list = []
        robustness_score_t_list = []
        parity_t_list = []
        equality_t_list = []

    
        counterfactual_fairness_s_list = []
        robustness_score_s_list = []
        parity_s_list = []
        equality_s_list = []

        
    
        for seed in range(2):
            param['seed'] += seed
            set_seed(param['seed'])

            # print(param)
    
            # Run the experiment and collect results
            test_teacher, test_acc, test_val, test_best, \
            counterfactual_fairness_t, robustness_score_t, parity_t, equality_t, \
            counterfactual_fairness_s, robustness_score_s, parity_s, equality_s = main()
    
            # Append results
            test_acc_list.append(test_acc)
            test_val_list.append(test_val)
            test_best_list.append(test_best)
            test_teacher_list.append(test_teacher)
    
            counterfactual_fairness_t_list.append(counterfactual_fairness_t)
            robustness_score_t_list.append(robustness_score_t)
            parity_t_list.append(parity_t)
            equality_t_list.append(equality_t)
            
    
            counterfactual_fairness_s_list.append(counterfactual_fairness_s)
            robustness_score_s_list.append(robustness_score_s)
            parity_s_list.append(parity_s)
            equality_s_list.append(equality_s)
            
    
            nni.report_intermediate_result(test_val)

        
    
        # Compute mean and std for all metrics
        results_mean_str = (
            f" Teacher AUC: {np.mean(test_teacher_list):.4f} ± {np.std(test_teacher_list):.4f}\n"
            f"Teacher - Parity Mean: {np.mean(parity_t_list):.4f} ± {np.std(parity_t_list):.4f}\n"
            f"Teacher - Equality Mean: {np.mean(equality_t_list):.4f} ± {np.std(equality_t_list):.4f}\n"
            f"Teacher - Counterfactual Fairness: {np.mean(counterfactual_fairness_t_list):.4f} ± {np.std(counterfactual_fairness_t_list):.4f}\n"
            f"Teacher - Robustness Mean: {np.mean(robustness_score_t_list):.4f} ± {np.std(robustness_score_t_list):.4f}\n"
            

            f"Student AUC: {np.mean(test_val_list):.4f} ± {np.std(test_val_list):.4f}\n"
            f"Student - Parity Mean: {np.mean(parity_s_list):.4f} ± {np.std(parity_s_list):.4f}\n"
            f"Student - Equality Mean: {np.mean(equality_s_list):.4f} ± {np.std(equality_s_list):.4f}\n"
            f"Student - Counterfactual Fairness: {np.mean(counterfactual_fairness_s_list):.4f} ± {np.std(counterfactual_fairness_s_list):.4f}\n"
            f"Student - Robustness Mean: {np.mean(robustness_score_s_list):.4f} ± {np.std(robustness_score_s_list):.4f}\n"
            
        )
    
        # Save mean/std results to file
        with open("experiment_results.txt", "a+") as f:
            f.write(results_mean_str + "\n")
    
        # Print results
        print(results_mean_str, flush=True)
    
        # Report final result
        nni.report_final_result(np.mean(test_val_list))


    outFile = open('../PerformMetrics.csv','a+', newline='')
    writer = csv.writer(outFile, dialect='excel')
    results = [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())]
    for v, k in param.items():
        results.append(k)
    
    if param['save_mode'] == 0:
        results.append(str(test_acc))
        results.append(str(test_val))
        results.append(str(test_best))
        results.append(str(test_teacher))

    else:  
        results.append(str(test_acc_list))
        results.append(str(test_val_list))
        results.append(str(test_best_list))
        results.append(str(test_teacher_list))
        results.append(str(np.mean(test_acc_list)))
        results.append(str(np.mean(test_val_list)))
        results.append(str(np.mean(test_best_list)))
        results.append(str(np.mean(test_teacher_list)))
        results.append(str(np.std(test_acc_list)))
        results.append(str(np.std(test_val_list)))
        results.append(str(np.std(test_best_list)))
        results.append(str(np.std(test_teacher_list)))
    writer.writerow(results)
