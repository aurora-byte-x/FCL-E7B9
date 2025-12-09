import os
from copy import deepcopy
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from tqdm import tqdm, trange
from torch.utils.data import DataLoader, Dataset, ConcatDataset, TensorDataset
from PIL import Image
from methods.base import BaseLearner
from einops import rearrange
from utils import (
    GenDataset,
    CilModel, 
    average_weights, 
    setup_seed,
    val,
    cal_cls_acc,
    cal_total_acc,
    cal_task_acc,
    kd_loss,
    AuxDataset,
    loss_PreCE,
    DataIter,
    dataloader_analysis,
    count_parameters
)
from ldm import DDIMSampler, LatentDiffusion
from omegaconf import OmegaConf
import torchvision.transforms as transforms

def vit_val(loader, model):
    resize = transforms.Resize(size=(224, 224), interpolation=transforms.InterpolationMode.BICUBIC)
    model.eval()
    model = model.cuda()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for _, input, target in loader:
            input = resize(input)
            input, target = input.cuda(), target.cuda()
            output = model(input)
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    return np.array(all_preds), np.array(all_targets)

class ours_cifar(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        if self.args['typ'] == 'diff':
            print('syn data')
            self.generator_init()
        #self.syn_imgs_dir = os.path.join("outputs/ours_cifar/cifar100/beta_0.5_tasks_10_seed_2025_users_5_g_10_50_4/", "syn_imgs")
        self.syn_imgs_dir = os.path.join(args['save_dir'], "syn_imgs")

    def model_init(self):
        print('model init info:')
        self._networks_list = {}
        self._old_networks_list = {}
        modelsindex = self.args["model_list"]
        for cid in range(self.args["num_users"]):
            tmp_network = CilModel(modelsindex[cid])
            self._networks_list[cid] = deepcopy(tmp_network)
            self._old_networks_list[cid] = None
            print('client',cid,': ',modelsindex[cid],'| para: ',count_parameters(self._networks_list[cid]))
        self._server_network = CilModel(modelsindex[-1]).cuda()
        self._old_server_network = None
        print('server: ',modelsindex[-1],'| para: ',count_parameters(self._server_network))
        for param in self._server_network.parameters():
            param.requires_grad = False
        print("freeze server model.")

########CL part
    def CL_train(self, data_manager, gen = False):
        setup_seed(self.seed)
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        print("="*20,"\n")
        print("CL task {} | from cls {} to cls {}".format(self._cur_task, self._known_classes, self._total_classes))
        self.init_data(data_manager)
        if gen:
            self.diffusion_train()
        print('known:',self._known_classes_set)
        self.CL_modify_data(data_manager.get_train_trsf())
        if self._cur_task == 0:
            self.model_init()
        self._server_network.update_fc(self._total_classes)
        print("server model trainable percent: {:.2f}%".format(
            count_parameters(self._server_network) / count_parameters(self._server_network, False) * 100
        ))
        for idx in range(self.args["num_users"]):
            self._networks_list[idx].update_fc(self._total_classes)
        self._fl_train()

    def _fl_train(self):
        log = ''
        #prog_bar = tqdm(range(self.args["com_round"]))
        for cl_ep in range(self.args["com_round"]):
            for idx in range(self.args["num_users"]):
                if self._cur_task == 0:
                    w = self._local_update(self._networks_list[idx], self.local_train_loader[idx])
                else:
                    w = self._local_finetune(self._networks_list[idx], self.local_train_loader[idx], self._old_networks_list[idx])
            # update global weights
            if self._cur_task == 0:
                self._dis_update()
            else:
                self._dis_fintune()
            

            # test
            if 1:
                tmp_preds, tmp_targets = vit_val(self.test_loader, self._server_network)
                glob_tot_acc = cal_total_acc(tmp_preds, tmp_targets)
                glob_cls_acc = cal_cls_acc(tmp_preds, tmp_targets)
                formatted_golb_cls_acc = [f"{100 * acc:.2f}" for acc in glob_cls_acc]

                client_tot_acc_list = []
                client_cls_acc_list = []
                for cid in range(self.args["num_users"]):
                    tmp_preds, tmp_targets = val(self.test_loader, self._networks_list[cid])
                    client_tot_acc = cal_total_acc(tmp_preds, tmp_targets)
                    client_cls_acc = cal_cls_acc(tmp_preds, tmp_targets)
                    formatted_client_cls_acc = [f"{100 * acc:.2f}" for acc in client_cls_acc]
                    client_tot_acc_list.append(client_tot_acc)
                    client_cls_acc_list.append(formatted_client_cls_acc)
                avg_client_tot_acc = np.around(np.mean(client_tot_acc_list), 2)

                #info=("EP {}/{} | server acc {} | client avg acc {} ".format(
                #    cl_ep+1, self.args["com_round"], glob_tot_acc,avg_client_tot_acc))
                #prog_bar.set_description(info)

                log_info=("EP {}/{} | server tot {} | client avg acc {} | client accs {} | server cls {} | client cls {} \n".format(
                    cl_ep+1, self.args["com_round"], glob_tot_acc,avg_client_tot_acc,client_tot_acc_list,formatted_golb_cls_acc,client_cls_acc_list))
                log += log_info
                print(log_info)
        #print(log)

    def _dis_update(self):
        all_images, all_labels, all_logits = self.compute_client_logits()
        ensemble_loader = self.aggregate_client_logits(all_images, all_labels, all_logits)
        self.distill4server_update(ensemble_loader)
        self.distill4clients_update(ensemble_loader)
    
    def _dis_fintune(self):
        all_images, all_labels, all_logits = self.compute_client_logits()
        ensemble_loader = self.aggregate_client_logits(all_images, all_labels, all_logits)
        self.distill4server_finetune(ensemble_loader)
        self.distill4clients_finetune(ensemble_loader)


            
    def _local_update(self, model, train_data_loader):
        model.cuda()
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        for _ in range(self.args["local_ep"]):
            for batch_idx, (_, images, labels) in enumerate(train_data_loader):
                images, labels = images.cuda(), labels.cuda()
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return model.state_dict()
    
    def _local_finetune(self, model, train_data_loader, teacher = None):
        teacher.eval()
        model.cuda()
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        for _ in range(self.args["local_ep"]):
            for batch_idx, (_, images, labels) in enumerate(train_data_loader):
                _, pre_imgs, pre_labels = self.pre_aux_iter.next()
                images, labels, pre_imgs, pre_labels = images.cuda(), labels.cuda(), pre_imgs.cuda(), pre_labels.cuda()
                fake_targets = labels - self._known_classes
                logits = model(images)
                loss_ce_cur = F.cross_entropy(logits[:, self._known_classes:], fake_targets)
                pre_logits = model(pre_imgs)
                with torch.no_grad():
                    pre_logits_teacher = teacher(pre_imgs)
                loss_kd_pre = kd_loss(
                    pre_logits[:, : self._known_classes],   
                    pre_logits_teacher.detach(),
                    2,
                )
                loss_ce_pre = F.cross_entropy(pre_logits[:, :self._known_classes], pre_labels)
                loss = loss_ce_cur + loss_kd_pre + loss_ce_pre
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return model.state_dict()
    
    def CL_modify_data(self, train_trsf):
        trsf = train_trsf
        # cur
        self.local_train_loader = []
        cur_aux_dataset = ConcatDataset([AuxDataset(self.syn_imgs_dir, i, self.args['cur_aux_size'], trsf) 
            for i in self.cur_task_classes])
        for idx in range(self.args["num_users"]):
            cur_loader = DataLoader(ConcatDataset([self.local_train_dataset[idx], cur_aux_dataset]), 
                           batch_size=self.args["local_bs"], shuffle=True, num_workers=4)
            self.local_train_loader.append(cur_loader)
            print(f"Client {idx} Cur Loader Info")
            dataloader_analysis(cur_loader)

        pub_cur_dataset = ConcatDataset([AuxDataset(self.syn_imgs_dir, i, self.args['cur_size'], trsf) 
            for i in self.cur_task_classes])
        self.pub_cur_loader = DataLoader(pub_cur_dataset, batch_size=self.args["local_bs"], shuffle=True, num_workers=4)
        print("Pub Cur Loader Info")
        dataloader_analysis(self.pub_cur_loader)
        
        # pre
        if self._cur_task > 0:
            pre_aux_dataset = ConcatDataset([AuxDataset(self.syn_imgs_dir, i, self.args['pre_aux_size'], trsf) 
                for i in self._known_classes_set])
            pre_aux_loader = DataLoader(pre_aux_dataset, batch_size=self.args["local_bs"], shuffle=True)
            self.pre_aux_iter = DataIter(pre_aux_loader)
            print(f"Pre Loader Info")
            dataloader_analysis(pre_aux_loader)
            
            pub_pre_dataset = ConcatDataset([AuxDataset(self.syn_imgs_dir, i, self.args['pre_size'], trsf) 
                for i in self._known_classes_set])
            pub_pre_loader = DataLoader(pub_pre_dataset, batch_size=self.args["local_bs"], shuffle=True)
            self.pub_pre_iter = DataIter(pub_pre_loader)
            print(f"Pub Pre Loader Info")
            dataloader_analysis(pub_pre_loader)

    def CL_after_task(self):
        self._known_classes = self._total_classes
        self._known_classes_set.update(self.cur_task_classes.tolist())  
        if self.args['typ'] == 'diff':
            pass
        else:
            for cid in range(self.args["num_users"]):
                self._old_networks_list[cid] = self._networks_list[cid].copy().freeze()
            self._old_server_network = self._server_network.copy().freeze()



    def compute_client_logits(self):
        all_logits = []
        all_images = []
        all_labels = []
        for client_idx in range(self.args["num_users"]):
            self._networks_list[client_idx].eval()
        with torch.no_grad():
            for batch_idx, (_, images, labels) in enumerate(self.pub_cur_loader):
                all_images.append(images)
                all_labels.append(labels)
                batch_logits = []
                images = images.cuda()
                for client_idx in range(self.args["num_users"]):
                    tmp_logits = self._networks_list[client_idx](images)
                    batch_logits.append(tmp_logits.detach().cpu())
                batch_mean = torch.mean(torch.stack(batch_logits), dim=0)
                all_logits.append(batch_mean)
        all_images = torch.cat(all_images, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_logits = torch.cat(all_logits, dim=0)
        return all_images, all_labels, all_logits
    
    def aggregate_client_logits(self, images, labels, client_logits):
        logits_dataset = TensorDataset(images, labels, client_logits)
        return DataLoader(
            logits_dataset,
            batch_size=self.args["local_bs"],
            shuffle=True,  
            num_workers=4
        )

    
    def distill4server_update(self,ensemble_loader):
        resize = transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
        self._server_network.train()
        optimizer = torch.optim.SGD(self._server_network.classifier.parameters(), lr=0.01, momentum=0.9)
        for ep in range(self.args["server_distill_epochs"]):
            for batch_idx, (images, labels, teacher_logits) in enumerate(ensemble_loader):
                images = resize(images)
                images, labels = images.cuda(), labels.cuda()
                teacher_logits = teacher_logits.cuda()
                logits = self._server_network(images)
                loss = kd_loss(
                    logits,
                    teacher_logits,
                    2,
                ) 
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def distill4server_finetune(self,ensemble_loader):
        resize = transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
        self._server_network.train()
        self._old_server_network.eval()
        optimizer = torch.optim.SGD(self._server_network.classifier.parameters(), lr=0.01, momentum=0.9)
        for ep in range(self.args["server_distill_epochs"]):
            for batch_idx, (images, labels, teacher_logits) in enumerate(ensemble_loader):
                images = resize(images)
                _, pre_imgs, pre_labels = self.pub_pre_iter.next()
                images, labels, pre_imgs, pre_labels = images.cuda(), labels.cuda(), pre_imgs.cuda(), pre_labels.cuda()
                #fake_targets = labels - self._known_classes
                logits = self._server_network(images)
                #loss_ce_cur = F.cross_entropy(logits[:, self._known_classes:], fake_targets)
                teacher_logits = teacher_logits.cuda()
                loss_kd_cur = kd_loss(
                    logits[:, self._known_classes:],
                    teacher_logits[:, self._known_classes:],
                    2,
                ) 
                pre_imgs = resize(pre_imgs)
                pre_logits = self._server_network(pre_imgs)
                with torch.no_grad():
                    pre_logits_teacher = self._old_server_network(pre_imgs)
                loss_kd_pre = kd_loss(
                    pre_logits[:, : self._known_classes],   
                    pre_logits_teacher.detach(),
                    2,
                )
                loss =  loss_kd_cur + loss_kd_pre
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def distill4clients_update(self,ensemble_loader):
        for client_idx in range(self.args["num_users"]):
            self._networks_list[client_idx].cuda()
            self._networks_list[client_idx].train()
            optimizer = torch.optim.SGD(self._networks_list[client_idx].parameters(), lr=0.01, momentum=0.9)
            for ep in range(self.args["client_distill_epochs"]):
                for batch_idx, (images, labels, teacher_logits) in enumerate(ensemble_loader):
                    images, teacher_logits = images.cuda(), teacher_logits.cuda()
                    logits = self._networks_list[client_idx](images)
                    loss = kd_loss(
                        logits,
                        teacher_logits,
                        2,
                    ) 
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

    def distill4clients_finetune(self,ensemble_loader):
        resize = transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
        for client_idx in range(self.args["num_users"]):
            self._networks_list[client_idx].cuda()
            self._networks_list[client_idx].train()
            optimizer = torch.optim.SGD(self._networks_list[client_idx].parameters(), lr=0.01, momentum=0.9)
            for ep in range(self.args["client_distill_epochs"]):
                for batch_idx, (images, labels, teacher_logits) in enumerate(ensemble_loader):
                    _, pre_imgs, _ = self.pub_pre_iter.next()
                    images, pre_imgs, teacher_logits = images.cuda(), pre_imgs.cuda(), teacher_logits.cuda()
                    logits = self._networks_list[client_idx](images)
                    loss_kd_cur = kd_loss(
                        logits[:, self._known_classes:],
                        teacher_logits[:, self._known_classes:],
                        2,
                    ) 
                    pre_logits = self._networks_list[client_idx](pre_imgs)
                    with torch.no_grad():
                        pre_imgs = resize(pre_imgs)
                        pre_logits_teacher = self._old_server_network(pre_imgs)
                    loss_kd_pre = kd_loss(
                        pre_logits[:, : self._known_classes],   
                        pre_logits_teacher.detach(),
                        2,
                    )
                    loss =  loss_kd_cur + loss_kd_pre
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

######
    def eval_task(self):
        global_preds, global_targets = vit_val(self.test_loader, self._server_network)
        assert len(global_preds) == len(global_targets), "Data length error."
        self.tot_acc_dict["global"].append(cal_total_acc(global_preds, global_targets))# total acc
        cls_acc = cal_cls_acc(global_preds, global_targets)
        formatted_cls_acc = [f"{acc * 100:.2f}" for acc in cls_acc]
        self.per_cls_acc_dict["global"].append(formatted_cls_acc)#cls acc
        self.per_task_acc_dict["global"].append(cal_task_acc(global_preds, global_targets, self._known_classes, self.each_task))# task acc

        for cid in range(self.args["num_users"]):
            usr_preds, usr_targets = val(self.test_loader, self._networks_list[cid])
            self.tot_acc_dict[cid].append(cal_total_acc(usr_preds, usr_targets))# total acc
            self.per_cls_acc_dict[cid].append(cal_cls_acc(usr_preds, usr_targets))#cls acc
        local_acc = np.array([self.tot_acc_dict[i][-1] for i in range(self.args["num_users"])])
        self.local_acc_mean_std.append({"mean": local_acc.mean(), "std": local_acc.std()})

    def log_metrics(self, print_to_console=True):
        log_str  = "\nEVAL:\n"
        log_str += "global_test:\n"
        log_str += "\tTot ACC curve: {}\n".format([tot_acc for tot_acc in self.tot_acc_dict["global"]])
        log_str += "\tPer Task ACC: {}\n".format(self.per_task_acc_dict["global"][-1])
        log_str += "\tPer Cls ACC: {}\n".format(self.per_cls_acc_dict["global"][-1])
        
        log_str += "local_test:\n"
        log_str += "\tACC: {:.2f} \u00B1 {:.2f}\n".format(self.local_acc_mean_std[-1]["mean"], self.local_acc_mean_std[-1]["std"])
        for i in range(self.args["num_users"]):
            log_str += "\tuser{}:".format(i)
            log_str += "\tACC: {}\n".format(self.tot_acc_dict[i][-1])
        if print_to_console:
            print(log_str)
        

#######generator
    def generator_init(self):
        self.config = OmegaConf.load(self.args['config'])
        self.config.model.params.ckpt_path = self.args['ldm_ckpt']
        self.config['model']["params"]['personalization_config']["params"]['num_classes'] = \
            self.args['increment']
        self._generator = LatentDiffusion(**self.config['model']["params"])
        self._generator.load_state_dict(
            torch.load(self.args['ldm_ckpt'], map_location="cpu")["state_dict"], 
            strict=False)
        self.generator_init_embedding = deepcopy(self._generator.embedding_manager.state_dict())
        self._generator.learning_rate =  self.config.data.params.batch_size * self.config.model.base_learning_rate
        print('generator init embedding loaded')

    def debug_only_diffusion_(self, data_manager):
        setup_seed(self.seed)
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        print("===========from cls {} to cls {}===========".format(self._known_classes, self._total_classes))
        self.init_data(data_manager)
        self.diffusion_train()

    def diffusion_train(self):
        self.G_modify_data()
        inv_text_embeds = self._class_inversion()
        self._synthesis_imgs(inv_text_embeds)

    def G_modify_data(self):
        print("---------------gen stage data info--------------")
        self.min_class_id, self.max_class_id = np.min(self.cur_task_classes), np.max(self.cur_task_classes)
        self.gen_data_iters = []
        for idx in range(self.args["num_users"]):
            local_gen_dataset = deepcopy(GenDataset(
                    input_np_array=self.local_train_dataset[idx].images,
                    class_ids=self.local_train_dataset[idx].labels,
                    min_class_id=self.min_class_id
                ))
            local_gen_loader = DataLoader(local_gen_dataset, batch_size=self.args['g_local_bs'], 
                        shuffle=True, num_workers=4)
            self.gen_data_iters.append(DataIter(local_gen_loader))
            print(f"Client {idx} Diffusion Loader Info")
            dataloader_analysis(local_gen_loader, gen=True)

    def _local_update_g(self, generator, gen_data_loader):
        generator.train()
        generator = generator.cuda()
        optim = generator.configure_optimizers()
        for _ in range(self.args["g_local_steps"]):
            batch = gen_data_loader.next()
            batch["image"] = batch["image"].cuda()
            loss, _ = generator.shared_step(batch)
            optim.zero_grad()
            loss.backward()
            optim.step()
        return generator.embedding_manager.state_dict()

    def _class_inversion(self):
        self._generator.embedding_manager.load_state_dict(self.generator_init_embedding)
        self._generator.cuda()
        prog_bar = tqdm(range(self.args["com_round_gen"]), desc='G train')
        for cl_ep in prog_bar:
            local_weights = []
            for idx in range(self.args["num_users"]):
                w = self._local_update_g(deepcopy(self._generator),self.gen_data_iters[idx])
                local_weights.append(deepcopy(w))
            global_weights = average_weights(local_weights, self.args['g_sigma'])
            self._generator.embedding_manager.load_state_dict(global_weights)
        inv_text_embeds = deepcopy(self._generator.embedding_manager.string_to_param_dict)
        return inv_text_embeds

    def _synthesis_imgs(self, inv_text_embeds):
        self._generator.embedding_manager.string_to_param_dict = inv_text_embeds
        sampler = DDIMSampler(self._generator)
        os.makedirs(self.syn_imgs_dir, exist_ok=True)
        prompt = "a photo of *"
        n_samples = 50
        scale = 10.0
        ddim_steps = 50
        ddim_eta = 0.0
        with torch.no_grad():
            for tmp_cls in self.cur_task_classes:
                outdir = os.path.join(self.syn_imgs_dir, str(tmp_cls))
                os.makedirs(outdir, exist_ok=True)
                tmp_cls_num = 0
                with self._generator.ema_scope():
                    uc = None
                    tmp_cls_tensor = torch.LongTensor([tmp_cls - self.min_class_id,] * n_samples)
                    if scale != 1.0:
                        uc = self._generator.get_learned_conditioning(n_samples * [""], tmp_cls_tensor)
                    for _ in trange(self.args['n_iter'], desc="Cls Sampling"):
                        c = self._generator.get_learned_conditioning(n_samples * [prompt], tmp_cls_tensor)
                        shape = [4, 32, 32]
                        samples_ddim, _ = sampler.sample(S=ddim_steps,
                                                        conditioning=c,
                                                        batch_size=n_samples,
                                                        shape=shape,
                                                        verbose=False,
                                                        unconditional_guidance_scale=scale,
                                                        unconditional_conditioning=uc,
                                                        eta=ddim_eta)
                        x_samples_ddim = self._generator.decode_first_stage(samples_ddim)
                        x_samples_ddim = torch.clamp((x_samples_ddim+1.0)/2.0, min=0.0, max=1.0)
                        for x_sample in x_samples_ddim:
                            x_sample = 255. * rearrange(x_sample.cpu().numpy(), 'c h w -> h w c')
                            Image.fromarray(x_sample.astype(np.uint8)).save(os.path.join(outdir,  f"{tmp_cls}-{tmp_cls_num}.jpg"))
                            tmp_cls_num += 1