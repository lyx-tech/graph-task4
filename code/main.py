import argparse
import logging
import random
import json
import os

import numpy as np
import torch

from torch.utils.data import DataLoader
from dataloader import TrainDataset, TestDataset
from args import parse_args
from tqdm import tqdm
from utils import *
from model import train_step, test_step, TransE, ConvE, RotatE
# os.environ["CUDA_VISIBLE_DEVICES"] = '3'
import matplotlib.pyplot as plt

def plot_metrics(args, train_loss_history, valid_mrr_history, test_mrr_history):
    # 创建可视化目录
    vis_dir = os.path.join(args.save_path, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    
    # 创建包含两个子图的图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # 绘制训练损失
    if train_loss_history:
        train_steps, train_loss = zip(*train_loss_history)
        ax1.plot(train_steps, train_loss, 'b-', label='Training Loss')
        ax1.set_xlabel('Training Steps')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.legend()
        ax1.grid(True)
    
    # 绘制MRR曲线
    if valid_mrr_history:
        valid_steps, valid_mrr = zip(*valid_mrr_history)
        ax2.plot(valid_steps, valid_mrr, 'g-', label=f'Valid MRR (max: {max(valid_mrr):.4f})')
    
    if test_mrr_history:
        test_steps, test_mrr = zip(*test_mrr_history)
        ax2.plot(test_steps, test_mrr, 'r--', label=f'Test MRR (max: {max(test_mrr):.4f})')
    
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel('Training Steps')
    ax2.set_ylabel('MRR Score')
    ax2.set_title('MRR Performance')
    ax2.legend()
    ax2.grid(True)
    
    # 保存图像
    save_path = os.path.join(vis_dir, f'{args.model}_performance.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Performance plots saved to {save_path}")
    
def main(args):
    # 为不同模型创建独立保存路径
    if args.save_path:
        args.save_path = os.path.join(args.save_path, f"{args.model}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path)
            
    if args.do_train and args.save_path is None:
        raise ValueError('Where do you want to save your trained model?')

    if args.save_path and not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    set_logger(args)

    logging.info("Loading data...")

    train, valid, test, headTailSelector, \
    entity2id, id2entity, relation2id, id2relation = build_data(path=args.data_path)

    all_true_triples = get_all_true_triples(train, valid, test)
    train_true_triples = get_all_true_triples(train, {}, {})

    relation2type = get_relation2type_dict(train, len(id2relation.keys()))

    data_size = len(train)
    nentity = len(entity2id.keys())
    nrelation = len(relation2id.keys())

    logging.info('Model: %s' % args.model)
    logging.info('Data Path: %s' % args.data_path)

    if args.model == "RotatE":
        kge_model = RotatE(
            model_name="RotatE",
            nentity=nentity,
            nrelation=nrelation,
            args=args
        )
    elif args.model == "ConvE":
        kge_model = ConvE(
            model_name="ConvE",
            nentity=nentity,
            nrelation=nrelation,
            args=args
        )
    elif args.model == "TransE":
        kge_model = TransE(
            model_name="TransE",
            nentity=nentity,
            nrelation=nrelation,
            args=args
        )

    logging.info('Model Parameter Configuration:')
    for name, param in kge_model.named_parameters():
        logging.info('Parameter %s: %s, require_grad = %s' % (name, str(param.size()), str(param.requires_grad)))

    if args.cuda:
        kge_model = kge_model.cuda()

    if args.do_train:
        train_loss_history = []  # 记录训练损失
        valid_mrr_history = []   # 记录验证集MRR
        test_mrr_history = []    # 记录测试集MRR
        # Set training dataloader iterator
        train_dataloader = DataLoader(
            TrainDataset(train, train_true_triples, headTailSelector, entity2id, id2entity, relation2id, id2relation, neg_ratio=args.neg_ratio),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=max(1, args.cpu_num),
            collate_fn=TrainDataset.collate_fn,
            pin_memory=True
        )

        # Set training configuration
        current_learning_rate = args.learning_rate
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, kge_model.parameters()), 
            lr=current_learning_rate, 
            weight_decay=0
        )
        # CosineLR = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1, gamma=0.5, last_epoch=-1)
        if args.warm_up_steps:
            warm_up_steps = args.warm_up_steps
        else:
            warm_up_steps = args.max_steps // 2

    if args.use_init:
        hidden_size = 100
        if hidden_size != args.hidden_dim:
            raise Exception("init embedding not equal model embedding")

        init_entity_embs, init_relation_embs = get_init_embeddings(
            args.data_path + "/relation2vec"+str(hidden_size)+".init",
            args.data_path + "/entity2vec"+str(hidden_size)+".init")

        kge_model.load_embedding(init_entity_embs, init_relation_embs)


    if args.do_valid:
        valid_dataloader_head = DataLoader(
            TestDataset(
                valid, all_true_triples, entity2id, id2entity, \
                relation2id, id2relation, "head", args.eval_type
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 2), 
            collate_fn=TestDataset.collate_fn,
            pin_memory=True
        )

        valid_dataloader_tail = DataLoader(
            TestDataset(
                valid, all_true_triples, entity2id, id2entity, \
                relation2id, id2relation, "tail", args.eval_type
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 2), 
            collate_fn=TestDataset.collate_fn,
            pin_memory=True
        )

        valid_dataset_list = [valid_dataloader_head, valid_dataloader_tail]

        test_dataloader_head = DataLoader(
            TestDataset(
                test, all_true_triples, entity2id, id2entity, \
                relation2id, id2relation, "head", args.eval_type
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 2), 
            collate_fn=TestDataset.collate_fn,
            pin_memory=True
        )

        test_dataloader_tail = DataLoader(
            TestDataset(
                test, all_true_triples, entity2id, id2entity, \
                relation2id, id2relation, "tail", args.eval_type
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 2), 
            collate_fn=TestDataset.collate_fn,
            pin_memory=True
        )

        test_dataset_list = [test_dataloader_head, test_dataloader_tail]

    if args.init_checkpoint:
        # Restore model from checkpoint directory
        logging.info('Loading checkpoint %s...' % args.init_checkpoint)
        checkpoint = torch.load(os.path.join(args.init_checkpoint, 'checkpoint'))
        init_step = checkpoint['step']
        kge_model.load_state_dict(checkpoint['model_state_dict'])
        if args.do_train:
            current_learning_rate = checkpoint['current_learning_rate']
            # warm_up_steps = checkpoint['warm_up_steps']
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    else:
        logging.info('Ramdomly Initializing Model...')
        init_step = 0

    step = init_step
    
    logging.info('Start Training...')
    logging.info('init_step = %d' % init_step)
    logging.info('batch_size = %d' % args.batch_size)
    logging.info('hidden_dim = %d' % args.hidden_dim)
    logging.info('lmbda = %f' % args.lmbda)

    if args.do_train:
        logging.info('learning_rate = %d' % current_learning_rate)
        max_val_value = 0
        training_logs = []
        step = init_step
        scheduler_step = args.scheduler_step
        # 关键修改1：直接基于step循环，而非epoch
        train_iterator = iter(train_dataloader)
        while step < args.max_steps:  # 严格限制最大步数
            try:
                batch = next(train_iterator)
                positive_batch, negative_batch, yp_batch, yn_batch = batch
            except StopIteration:  # 遍历完一个epoch后重新加载数据
                train_iterator = iter(train_dataloader)
                batch = next(train_iterator)
                positive_batch, negative_batch, yp_batch, yn_batch = batch
            log = train_step(kge_model, optimizer, (positive_batch, negative_batch, yp_batch, yn_batch), args)
            training_logs.append(log)

                # 记录训练损失
            if step % args.log_steps == 0:
                avg_loss = sum([log['loss'] for log in training_logs]) / len(training_logs)
                train_loss_history.append((step, avg_loss))
        
            # 验证时记录指标
            if args.do_valid and step % args.valid_steps == 0:
                metrics = test_step( kge_model, valid, valid_dataset_list, entity2id,  id2entity, relation2id, id2relation, relation2type, args)
                valid_mrr_history.append((step, metrics['MRR']))
        
            # 测试时记录指标
            if args.do_test and step == args.max_steps - 1:  # 最后一步测试
                metrics = test_step( kge_model, test, test_dataset_list, entity2id, id2entity, relation2id, id2relation, relation2type, args)
                test_mrr_history.append((step, metrics['MRR']))

            # 原有的日志、验证和保存逻辑
            if step % args.save_checkpoint_steps == 0:
                save_variable_list = {
                    'step': step,
                    'current_learning_rate': current_learning_rate,
                    'warm_up_steps': warm_up_steps
                }
                # save_model(kge_model, optimizer, save_variable_list, args)

            if step % args.log_steps == 0:
                metrics = {}
                for metric in training_logs[0].keys():
                    metrics[metric] = sum([log[metric] for log in training_logs]) / len(training_logs)
                log_metrics('Training average', step, metrics)
                training_logs = []

            if step % scheduler_step == 0:
                scheduler.step()

            if args.do_valid and step % args.valid_steps == 0:
                logging.info('Evaluating on Valid Dataset...')
                metrics = test_step(kge_model, valid, valid_dataset_list,
                                entity2id, id2entity, relation2id, id2relation, relation2type, args)
                if metrics['MRR'] > max_val_value:
                    max_val_value = metrics['MRR']
                    log_metrics('Valid', step, metrics)
                    save_variable_list = {
                        'step': step,
                        'current_learning_rate': current_learning_rate,
                        'warm_up_steps': warm_up_steps
                    }
                    save_model(kge_model, optimizer, save_variable_list, args, True)
                    logging.info("Max MRR, now evaluate test dataset")
                else:
                    log_metrics('Valid', step, metrics)

            step += 1

        # 训练结束后保存最终模型
        save_variable_list = {
            'step': step,
            'current_learning_rate': current_learning_rate,
            'warm_up_steps': warm_up_steps
        }
        plot_metrics(args, train_loss_history, valid_mrr_history, test_mrr_history)

    if args.do_test:
        logging.info('Evaluating on Test Dataset...')
        metrics = test_step( kge_model,test,test_dataset_list,entity2id, id2entity,relation2id,id2relation,relation2type,args)
        log_metrics('Test', step, metrics)

if __name__ == '__main__':
    main(parse_args())
