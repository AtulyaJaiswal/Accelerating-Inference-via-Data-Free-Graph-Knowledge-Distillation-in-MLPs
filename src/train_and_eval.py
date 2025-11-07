import copy
import torch
import numpy as np
# from pathlib import Path
import torch.nn.functional as F
from utils import *
from dataloader import * 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Training for teacher GNNs
def train(model, g, feats, labels, criterion, optimizer, idx):

    model.train()

    logits = model(g, feats)
    out = logits.log_softmax(dim=1)
    loss = criterion(out[idx], labels[idx])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def evaluate_counter (model,g,feats):
    model.eval()
    with torch.no_grad():
        logits = model(g, feats)
        out = logits.log_softmax(dim=1)
    return out 
  

# Testing for teacher GNNs
def evaluate(model, g, feats):

    model.eval()

    with torch.no_grad():
        logits = model(g, feats)
        out = logits.log_softmax(dim=1)

    return logits, out


drop_feature_rate = 0.4
alpha = 0
beta = 0
gamma = 0

# Training for student MLPs
def train_mini_batch(model, edge_idx, feats, labels, out_t_all, criterion_l, criterion_t, optimizer, idx, param, sens_idx, sens):
    model.train()
    feats_noisy_uf = drop_feature(feats.to(device), drop_feature_rate, sens_idx, sens_flag=False)
    feats_noisy_f = drop_feature(feats.to(device), drop_feature_rate, sens_idx)
    
    logits_noisy_uf = model(None, feats_noisy_uf)
    logits_noisy_f = model(None, feats_noisy_f)
    out_noisy_uf = logits_noisy_uf.log_softmax(dim=1)
    out_noisy_f = logits_noisy_f.log_softmax(dim=1)
    
    loss_kd_uf = criterion_t((logits_noisy_uf/param['tau']).log_softmax(dim=1)[edge_idx[0]], (out_t_all/param['tau']).log_softmax(dim=1)[edge_idx[1]])
    loss_kd_f = criterion_t((logits_noisy_f/param['tau']).log_softmax(dim=1)[edge_idx[0]], (out_t_all/param['tau']).log_softmax(dim=1)[edge_idx[1]])
    loss_kd = loss_kd_uf + loss_kd_f
    
    # consitenscy between the outputs
    loss_consistency = torch.norm(logits_noisy_uf - logits_noisy_f, p=2, dim=1).mean()
    
    # Compute orthogonality loss for both outputs
    out_noisy_uf = F.normalize(logits_noisy_uf, p=2, dim=1)
    out_noisy_f = F.normalize(logits_noisy_f, p=2, dim=1)

    loss_orth_uf = orthogonality_loss(out_noisy_uf)
    loss_orth_f = orthogonality_loss(out_noisy_f)
    loss_orth = loss_orth_uf + loss_orth_f

    
     
    # Final Loss
    loss = alpha * loss_consistency  + beta * loss_orth + gamma * loss_kd  

    
    optimizer.zero_grad()
    loss.backward(retain_graph=True) 
    optimizer.step()
    
    return alpha * loss_consistency.item() , beta * loss_orth.item() + gamma * loss_kd.item() 


def evaluate_mini_batch_counter (model, feats):
    model.eval()

    with torch.no_grad():
        logits = model(None, feats)
        out = logits.log_softmax(dim=1)
    return out 

  
# Testing for student MLPs
def evaluate_mini_batch(model, feats):

    model.eval()

    with torch.no_grad():
        logits = model(None, feats)
        out = logits.log_softmax(dim=1)

    return logits, out


def train_teacher(param, model, g, feats, labels, indices, criterion, evaluator, optimizer,sens_idx,sens):

    if param['exp_setting'] == 'tran':
        idx_train, idx_val, idx_test = indices
    else:
        obs_idx_train, obs_idx_val, obs_idx_test, idx_obs, idx_test_ind = indices
        obs_feats = feats[idx_obs]
        obs_labels = labels[idx_obs]
        obs_g = g.subgraph(idx_obs).to(device)

    g = g.to(device)

    es = 0
    val_best = 0
    test_val = 0
    test_best = 0

    for epoch in range(1, param["max_epoch"] + 1):
        if param['exp_setting'] == 'tran':
            train_loss = train(model, g, feats, labels, criterion, optimizer, idx_train)
            _, out = evaluate(model, g, feats)
            train_acc = evaluator(out[idx_train], labels[idx_train])
            val_acc = evaluator(out[idx_val], labels[idx_val])
            test_acc = evaluator(out[idx_test], labels[idx_test])
        else:
            train_loss = train(model, obs_g, obs_feats, obs_labels, criterion, optimizer, obs_idx_train)
            _, obs_out = evaluate(model, obs_g, obs_feats)
            train_acc = evaluator(obs_out[obs_idx_train], obs_labels[obs_idx_train])
            val_acc = evaluator(obs_out[obs_idx_val], obs_labels[obs_idx_val])
            _, out = evaluate(model, g, feats)
            test_acc = evaluator(out[idx_test_ind], labels[idx_test_ind])


      
        counter_features = feats.clone()
        counter_features[:, sens_idx] = 1 - counter_features[:, sens_idx]
        counter_output = evaluate_counter(model,g,counter_features.to(device))
        noisy_features = feats.clone() + torch.ones(feats.shape).normal_(0, 1).to(device)
        noisy_output = evaluate_counter(model,g,noisy_features.to(device))
        
        output_preds = out.argmax(1)
        counter_output_preds = counter_output.argmax(1)
        noisy_output_preds = noisy_output.argmax(1)
        counterfactual_fairness = 1 - (output_preds.eq(counter_output_preds)[idx_test].sum().item()/idx_test.shape[0])
        robustness_score = 1 - (output_preds.eq(noisy_output_preds)[idx_test].sum().item()/idx_test.shape[0])
        
        parity, equality = fair_metric(output_preds[idx_test].cpu().numpy(), labels[idx_test].cpu().numpy(), sens[idx_test].numpy())


  
           
        if epoch % 1 == 0:
            print("\033[0;30;46m [{}] Val Best: {:.4f} | Test Val: {:.4f} | Test Best: {:.4f} | Fairness: {:,.4f} | Robustness {:.4f} | parity {:.4f} | equality {:.4f}".format(
                                        epoch, val_best, test_val, test_best, counterfactual_fairness, robustness_score,parity, equality ))

        if test_acc > test_best:
            test_best = test_acc

        if val_acc >= val_best:
            val_best = val_acc
            test_val = test_acc
            parity = parity
            equality = equality
            counterfactual_fairness = counterfactual_fairness
            robustness_score = robustness_score
            state = copy.deepcopy(model.state_dict())
            es = 0
        else:
            es += 1
            
        if es == 50:
            print("Early stopping!")
            break


    model.load_state_dict(state)
    model.eval()
    if param['exp_setting'] == 'tran':
        out, _ = evaluate(model, g, feats)
    else:
        obs_out, _ = evaluate(model, obs_g, obs_feats)
        out, _ = evaluate(model, g, feats)
        out[idx_obs] = obs_out

    return out, test_acc, test_val, test_best, state, counterfactual_fairness, robustness_score,parity, equality


def train_student(param, model, g, feats, labels, out_t_all, indices, criterion_l, criterion_t, evaluator, optimizer, KD_model,sens_idx,sens):

    if param['exp_setting'] == 'tran':
        idx_train, idx_val, idx_test = indices
        num_node = feats.shape[0]
        edge_idx_list = extract_indices(g)
    else:
        obs_idx_train, obs_idx_val, obs_idx_test, idx_obs, idx_test_ind = indices
        obs_feats = feats[idx_obs]
        obs_labels = labels[idx_obs]
        obs_out_t = out_t_all[idx_obs]
        num_node = obs_feats.shape[0]
        edge_idx_list = extract_indices(g.subgraph(idx_obs))

    es = 0
    val_best = 0
    test_val = 0
    test_best = 0

    for epoch in range(1, param["max_epoch"] + 1):

        if epoch == 1:
            edge_idx = edge_idx_list[0]   

        elif (epoch >= 50 and epoch % 10 == 0 and param['dataset'] == 'ogbn-arxiv') or (epoch >= 50 and param['dataset'] != 'ogbn-arxiv' and param['teacher'] != 'GCN') or (epoch > 50 and param['dataset'] != 'ogbn-arxiv' and param['teacher'] == 'GCN'):
            if param['exp_setting'] == 'tran':
                KD_model.updata(out_t_all.detach().cpu().numpy(), logits_s.detach().cpu().numpy())
            else:
                KD_model.updata(obs_out_t.detach().cpu().numpy(), logits_s.detach().cpu().numpy())
            KD_prob = KD_model.predict_prob()
            sampling_mask = torch.ones(edge_idx_list[1].shape, dtype=torch.bool) 
            #sampling_mask = torch.bernoulli(torch.tensor(KD_prob[edge_idx_list[1][1]])).bool() 
            edge_idx = torch.masked_select(edge_idx_list[1], sampling_mask).view(2, -1).detach().cpu().numpy().swapaxes(1, 0)

            edge_idx = edge_idx.tolist()
            for i in range(num_node):
                edge_idx.append([i, i])
            edge_idx = np.array(edge_idx).swapaxes(1, 0)            
            

        if param['exp_setting'] == 'tran':
            loss_l, loss_t = train_mini_batch(model, edge_idx, feats, labels, out_t_all, criterion_l, criterion_t, optimizer, idx_train, param, sens_idx, sens)
            logits_s, out = evaluate_mini_batch(model, feats)
            train_acc = evaluator(out[idx_train], labels[idx_train])
            val_acc = evaluator(out[idx_val], labels[idx_val])
            test_acc = evaluator(out[idx_test], labels[idx_test])

        else:
            loss_l, loss_t = train_mini_batch(model, edge_idx, obs_feats, obs_labels, obs_out_t, criterion_l, criterion_t, optimizer, obs_idx_train, param, sens_idx)
            logits_s, obs_out = evaluate_mini_batch(model, obs_feats)
            train_acc = evaluator(obs_out[obs_idx_train], obs_labels[obs_idx_train])
            val_acc = evaluator(obs_out[obs_idx_val], obs_labels[obs_idx_val])
            _, out = evaluate_mini_batch(model, feats)
            test_acc = evaluator(out[idx_test_ind], labels[idx_test_ind])

      
        counter_features = feats.clone()
        counter_features[:, sens_idx] = 1 - counter_features[:, sens_idx]
        counter_features = counter_features.to(device)
        counter_output = evaluate_mini_batch_counter(model,counter_features)
        noisy_features = feats.clone() + torch.ones(feats.shape).normal_(0, 1).to(device)
        noisy_features = noisy_features.to(device)
        noisy_output = evaluate_mini_batch_counter(model,noisy_features)
        
        #output_preds = output.max(1)[1].type_as(labels)
        output_preds = out.argmax(1)
        counter_output_preds = counter_output.argmax(1)
        noisy_output_preds = noisy_output.argmax(1)
        counterfactual_fairness = 1 - (output_preds.eq(counter_output_preds)[idx_test].sum().item()/idx_test.shape[0])
        robustness_score = 1 - (output_preds.eq(noisy_output_preds)[idx_test].sum().item()/idx_test.shape[0])
        
        parity, equality = fair_metric(output_preds[idx_test].cpu().numpy(), labels[idx_test].cpu().numpy(), sens[idx_test].numpy())


        if epoch % 1 == 0:
            print("\033[0;30;43m [{}]  Val Best: {:.4f}, Test Val: {:.4f}, Test Best: {:.4f}| Fairness: {:,.4f} | Robustness {:.4f} | parity {:.4f} | equality {:.4f}".format(
                                        epoch, val_best, test_val, test_best, counterfactual_fairness, robustness_score,parity, equality))

        if test_acc > test_best:
            test_best = test_acc

        if val_acc >= val_best:
            val_best = val_acc
            test_val = test_acc
            parity = parity
            equality = equality
            counterfactual_fairness = counterfactual_fairness
            robustness_score = robustness_score
            state = copy.deepcopy(model.state_dict())
            es = 0
        else:
            es += 1
            
        if es == 50:
            print("Early stopping!")
            break

    model.load_state_dict(state)
    model.eval()
    if param['exp_setting'] == 'tran':
        out, _ = evaluate_mini_batch(model, feats)
    else:
        obs_out, _ = evaluate_mini_batch(model, obs_feats)
        out, _ = evaluate_mini_batch(model, feats)
        out[idx_obs] = obs_out

    return out, test_acc, test_val, test_best, state, counterfactual_fairness, robustness_score,parity, equality
