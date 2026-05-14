"""
Main.py — DiffKG + 冷启动 + 扩展评估 的主流程。

相比原版的关键修改:
1. prepareModel 之后插入 ColdStartInitializer.apply_init,改写冷启动用户的 uEmbeds
2. testEpoch 用 ExtendedEvaluator 替换原版的简单 Recall/NDCG
3. 测试前做可选的"推理时融合"(cold_start_mode=full)
4. 训练流程支持 --no_diffusion / --no_ssl 消融
"""

import json
import os
import random
import numpy as np
import torch
import torch as t

from Params import args
from DataHandler import DataHandler
from Model import Model, Denoise, GaussianDiffusion
from Utils.Utils import pairPredict, calcRegLoss, contrastLoss
import Utils.TimeLogger as logger
from Utils.TimeLogger import log

from ColdStart.profile_init import ColdStartInitializer, fuse_cold_user_embeds
from Metrics.extended_metrics import ExtendedEvaluator, format_metrics_for_log
from DataGen.load_static_profiles import load_static_profiles

class Coach:
    def __init__(self, handler):
        self.handler = handler

        print("USER", args.user, "ITEM", args.item)
        print("NUM OF INTERACTIONS", self.handler.trnLoader.dataset.__len__())
        self.metrics = dict()
        mets = ["Loss", "preLoss", "Recall", "NDCG"]
        for met in mets:
            self.metrics["Train" + met] = list()
            self.metrics["Test" + met] = list()

        # 冷启动模块(在 prepareModel 之后初始化使用)
        self.cold_initializer = None

        # 扩展评估器(LoadData 之后才能初始化,因为依赖 handler.tstLoader)
        ks = json.loads(args.metric_ks)
        self.evaluator = ExtendedEvaluator(handler, ks=ks, use_full=args.full_metrics, topk_default=args.topk)
        
        self.static_profiles = load_static_profiles(args.data)
        if self.static_profiles:
            print(f"[Main] 已加载静态属性: {len(self.static_profiles)} 用户")
        else:
            print("[Main] 静态属性加载失败，冷启动将回退到行为相似度")


    def makePrint(self, name, ep, reses, save):
        ret = "Epoch %d/%d, %s: " % (ep, args.epoch, name)
        for metric in reses:
            val = reses[metric]
            if isinstance(val, (int, float)):
                ret += "%s = %.4f, " % (metric, val)
            else:
                ret += "%s = %s, " % (metric, val)
            tem = name + metric
            if save and tem in self.metrics:
                self.metrics[tem].append(val)
        ret = ret[:-2] + "  "
        return ret

    def run(self):
        self.prepareModel()
        log("Model Prepared")

        # === 冷启动初始化 hook(关键集成点)===
        if args.cold_start_mode != 'off':
            from ColdStart.profile_init import ColdStartInitializer
            self.cold_initializer = ColdStartInitializer(
                self.handler,
                static_profiles=self.static_profiles,   # ← 唯一新增参数
            )
            self.cold_initializer.apply_init(self.model)
            log("Cold Start Initialized (static-profile-guided)")
        # ===================================

        log("Model Initialized")

        recallMax = 0
        ndcgMax = 0
        bestEpoch = 0

        for ep in range(0, args.epoch):
            tstFlag = ep % args.tstEpoch == 0
            reses = self.trainEpoch()
            log(self.makePrint("Train", ep, reses, tstFlag))
            if tstFlag:
                test_reses = self.testEpoch()
                # 主指标:用 Recall@topk 作为 best 跟踪
                main_recall_key = f"Recall@{args.topk}"
                main_ndcg_key = f"NDCG@{args.topk}"
                if main_recall_key in test_reses and test_reses[main_recall_key] > recallMax:
                    recallMax = test_reses[main_recall_key]
                    ndcgMax = test_reses[main_ndcg_key]
                    bestEpoch = ep
                log("Test Epoch %d: %s" % (ep, format_metrics_for_log(test_reses)))
            print()

        print("=" * 70)
        print(f"Best epoch : {bestEpoch} , Recall@{args.topk} : {recallMax:.4f} , " f"NDCG@{args.topk} : {ndcgMax:.4f}")
        print("=" * 70)

    def prepareModel(self):
        self.model = Model(self.handler).cuda()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)

        self.diffusion_model = GaussianDiffusion(args.noise_scale, args.noise_min, args.noise_max, args.steps).cuda()
        out_dims = eval(args.dims) + [args.entity_n]
        in_dims = out_dims[::-1]
        self.denoise_model = Denoise(in_dims, out_dims, args.d_emb_size, norm=args.norm).cuda()
        self.denoise_opt = torch.optim.Adam(self.denoise_model.parameters(), lr=args.lr, weight_decay=0)

    def trainEpoch(self):
        trnLoader = self.handler.trnLoader
        trnLoader.dataset.negSampling()
        epLoss, epRecLoss, epClLoss = 0, 0, 0
        epDiLoss, epUKLoss = 0, 0
        steps = trnLoader.dataset.__len__() // args.batch

        diffusionLoader = self.handler.diffusionLoader

        # ===== 阶段 1:训练扩散模型(可消融关闭)=====
        if not args.no_diffusion:
            for i, batch in enumerate(diffusionLoader):
                batch_item, batch_index = batch
                batch_item, batch_index = batch_item.cuda(), batch_index.cuda()

                ui_matrix = self.handler.ui_matrix
                iEmbeds = self.model.getEntityEmbeds().detach()
                uEmbeds = self.model.getUserEmbeds().detach()

                self.denoise_opt.zero_grad()

                diff_loss, ukgc_loss = self.diffusion_model.training_losses(self.denoise_model, batch_item, ui_matrix, uEmbeds, iEmbeds, batch_index)
                loss = diff_loss.mean() * (1 - args.e_loss) + ukgc_loss.mean() * args.e_loss

                epDiLoss += diff_loss.mean().item()
                epUKLoss += ukgc_loss.mean().item()

                loss.backward()
                self.denoise_opt.step()

                log("Diffusion Step %d/%d" % (i, diffusionLoader.dataset.__len__() // args.batch), save=False, oneline=True)

            log("")
            log("Start to re-build kg")

            with torch.no_grad():
                h_list, t_list = [], []
                for _, batch in enumerate(diffusionLoader):
                    batch_item, batch_index = batch
                    batch_item = batch_item.cuda()
                    batch_index = batch_index.cuda()
                    denoised_batch = self.diffusion_model.p_sample(self.denoise_model, batch_item, args.sampling_steps)
                    top_item, indices_ = torch.topk(denoised_batch, k=args.rebuild_k)
                    for i in range(batch_index.shape[0]):
                        for j in range(indices_[i].shape[0]):
                            h_list.append(batch_index[i])
                            t_list.append(indices_[i][j])

                edge_set = set()
                for index in range(len(h_list)):
                    edge_set.add((int(h_list[index].cpu().numpy()), int(t_list[index].cpu().numpy())))
                # 加反向边
                add_h, add_t = [], []
                for index in range(len(h_list)):
                    if (int(t_list[index].cpu().numpy()), int(h_list[index].cpu().numpy())) not in edge_set:
                        add_h.append(t_list[index])
                        add_t.append(h_list[index])
                h_list += add_h
                t_list += add_t

                relation_dict = self.handler.relation_dict
                denoised_edges = []
                for index in range(len(h_list)):
                    try:
                        denoised_edges.append([h_list[index], t_list[index], relation_dict[int(h_list[index].cpu().numpy())][int(t_list[index].cpu().numpy())]])
                    except Exception:
                        continue
                if len(denoised_edges) == 0:
                    denoisedKG = None
                else:
                    graph_tensor = torch.tensor(denoised_edges)
                    index_ = graph_tensor[:, :-1]
                    type_ = graph_tensor[:, -1]
                    denoisedKG = (index_.t().long().cuda(), type_.long().cuda())

            log("KG built!")

            if denoisedKG is not None:
                with torch.no_grad():
                    index_, type_ = denoisedKG
                    mask = ((torch.rand(type_.shape[0]) + args.keepRate).floor()).type(torch.bool)
                    denoisedKG = (index_[:, mask], type_[mask])
                    self.generatedKG = denoisedKG
            else:
                self.generatedKG = None
        else:
            # 消融:不跑扩散,直接用原始 KG
            self.generatedKG = None

        # ===== 阶段 2:主推荐模型训练 =====
        for i, tem in enumerate(trnLoader):
            ancs, poss, negs = tem
            ancs = ancs.long().cuda()
            poss = poss.long().cuda()
            negs = negs.long().cuda()

            self.opt.zero_grad()

            denoisedKG = self.generatedKG  # 可能为 None(no_diffusion 或 重建失败)

            if args.cl_pattern == 0 and denoisedKG is not None:
                usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, kg=denoisedKG)
            else:
                usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj)

            ancEmbeds = usrEmbeds[ancs]
            posEmbeds = itmEmbeds[poss]
            negEmbeds = itmEmbeds[negs]

            scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
            bprLoss = -(scoreDiff).sigmoid().log().sum() / args.batch
            regLoss = calcRegLoss(self.model) * args.reg

            # 对比学习损失(可消融)
            if not args.no_ssl and denoisedKG is not None:
                if args.cl_pattern == 0:
                    usrEmbeds_kg, itmEmbeds_kg = self.model(self.handler.torchBiAdj)
                else:
                    usrEmbeds_kg, itmEmbeds_kg = self.model(self.handler.torchBiAdj, kg=denoisedKG)
                denoisedKGEmbeds = torch.concat([usrEmbeds, itmEmbeds], dim=0)
                kgEmbeds = torch.concat([usrEmbeds_kg, itmEmbeds_kg], dim=0)
                clLoss = (contrastLoss(kgEmbeds[args.user :], denoisedKGEmbeds[args.user :], poss, args.temp) + contrastLoss(kgEmbeds[: args.user], denoisedKGEmbeds[: args.user], ancs, args.temp)) * args.ssl_reg
            else:
                clLoss = torch.tensor(0.0, device=ancEmbeds.device)

            loss = bprLoss + regLoss + clLoss

            epLoss += loss.item()
            epRecLoss += bprLoss.item()
            epClLoss += clLoss.item() if isinstance(clLoss, torch.Tensor) else clLoss

            loss.backward()
            self.opt.step()

            log("Step %d/%d: loss = %.3f, regLoss = %.3f" % (i, steps, loss, regLoss), save=False, oneline=True)

        ret = dict()
        ret["Loss"] = epLoss / max(1, steps)
        ret["recLoss"] = epRecLoss / max(1, steps)
        ret["clLoss"] = epClLoss / max(1, steps)
        ret["diLoss"] = epDiLoss / max(1, diffusionLoader.dataset.__len__())
        ret["UKGCLoss"] = epUKLoss / max(1, diffusionLoader.dataset.__len__())
        return ret

    def testEpoch(self):
        with torch.no_grad():
            denoisedKG = getattr(self, "generatedKG", None)
            if args.cl_pattern == 0 and denoisedKG is not None:
                usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, mess_dropout=False, kg=denoisedKG)
            else:
                usrEmbeds, itmEmbeds = self.model(self.handler.torchBiAdj, mess_dropout=False)

            # 推理时融合(只在 full 模式生效)
            if args.cold_start_mode == "full" and self.cold_initializer is not None:
                usrEmbeds = fuse_cold_user_embeds(usrEmbeds, self.cold_initializer.sim_indices_t, self.cold_initializer.sim_weights_t, self.cold_initializer.is_cold_t, alpha=args.cold_alpha)

        # 用扩展评估器算所有指标
        metrics = self.evaluator.evaluate(usrEmbeds, itmEmbeds)
        # 兼容原代码:把主指标加上无后缀的 "Recall"/"NDCG"(给 makePrint 用)
        metrics["Recall"] = metrics.get(f"Recall@{args.topk}", 0.0)
        metrics["NDCG"] = metrics.get(f"NDCG@{args.topk}", 0.0)
        return metrics


def seed_it(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)


if __name__ == "__main__":
    seed_it(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    logger.saveDefault = True

    log("Start")
    handler = DataHandler()
    handler.LoadData()
    log("Load Data")

    coach = Coach(handler)
    coach.run()
