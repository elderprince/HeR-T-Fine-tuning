import os
import zss
import yaml
import torch
import random

from zss import Node
from PIL import Image
from hashlib import sha1
from nltk import edit_distance
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from transformers import VisionEncoderDecoderModel, DonutProcessor
from typing import Any, Dict, List, Union

class JSONParseEvaluator:
    """
    Calculate n-TED(Normalized Tree Edit Distance) based accuracy and F1 accuracy score
    """

    @staticmethod
    def flatten(data: dict):
        """
        Convert Dictionary into Non-nested Dictionary
        Example:
            input(dict)
                {
                    "menu": [
                        {"name" : ["cake"], "count" : ["2"]},
                        {"name" : ["juice"], "count" : ["1"]},
                    ]
                }
            output(list)
                [
                    ("menu.name", "cake"),
                    ("menu.count", "2"),
                    ("menu.name", "juice"),
                    ("menu.count", "1"),
                ]
        """
        flatten_data = list()

        def _flatten(value, key=""):
            if type(value) is dict:
                for child_key, child_value in value.items():
                    _flatten(child_value, f"{key}.{child_key}" if key else child_key)
            elif type(value) is list:
                for value_item in value:
                    _flatten(value_item, key)
            else:
                flatten_data.append((key, value))

        _flatten(data)
        return flatten_data

    @staticmethod
    def update_cost(node1: Node, node2: Node):
        """
        Update cost for tree edit distance.
        If both are leaf node, calculate string edit distance between two labels (special token '<leaf>' will be ignored).
        If one of them is leaf node, cost is length of string in leaf node + 1.
        If neither are leaf node, cost is 0 if label1 is same with label2 othewise 1
        """
        label1 = node1.label
        label2 = node2.label
        label1_leaf = "<leaf>" in label1
        label2_leaf = "<leaf>" in label2
        if label1_leaf == True and label2_leaf == True:
            return edit_distance(label1.replace("<leaf>", ""), label2.replace("<leaf>", ""))
        elif label1_leaf == False and label2_leaf == True:
            return 1 + len(label2.replace("<leaf>", ""))
        elif label1_leaf == True and label2_leaf == False:
            return 1 + len(label1.replace("<leaf>", ""))
        else:
            return int(label1 != label2)

    @staticmethod
    def insert_and_remove_cost(node: Node):
            return 1

    def normalize_dict(self, data: Union[Dict, List, Any]):
        """
        Sort by value, while iterate over element if data is list
        """
        if not data:
            return {}

        if isinstance(data, dict):
            new_data = dict()
            for key in sorted(data.keys(), key=lambda k: (len(k), k)):
                value = self.normalize_dict(data[key])
                if value:
                    if not isinstance(value, list):
                        value = [value]
                    new_data[key] = value

        elif isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                new_data = []
                for item in data:
                    item = self.normalize_dict(item)
                    if item:
                        new_data.append(item)
            else:
                new_data = [str(item).strip() for item in data if type(item) in {str, int, float} and str(item).strip()]
        else:
            new_data = [str(data).strip()]

        return new_data

    def cal_f1(self, preds: List[dict], answers: List[dict]):
        """
        Calculate global F1 accuracy score (field-level, micro-averaged) by counting all true positives, false negatives and false positives
        """
        total_tp, total_fn_or_fp = 0, 0
        for pred, answer in zip(preds, answers):
            pred, answer = self.flatten(self.normalize_dict(pred)), self.flatten(self.normalize_dict(answer))
            for field in pred:
                if field in answer:
                    total_tp += 1
                    answer.remove(field)
                else:
                    total_fn_or_fp += 1
            total_fn_or_fp += len(answer)
        return total_tp / (total_tp + total_fn_or_fp / 2)

    def construct_tree_from_dict(self, data: Union[Dict, List], node_name: str = None):
        """
        Convert Dictionary into Tree

        Example:
            input(dict)

                {
                    "menu": [
                        {"name" : ["cake"], "count" : ["2"]},
                        {"name" : ["juice"], "count" : ["1"]},
                    ]
                }

            output(tree)
                                     <root>
                                       |
                                     menu
                                    /    \
                             <subtree>  <subtree>
                            /      |     |      \
                         name    count  name    count
                        /         |     |         \
                  <leaf>cake  <leaf>2  <leaf>juice  <leaf>1
         """
        if node_name is None:
            node_name = "<root>"

        node = Node(node_name)

        if isinstance(data, dict):
            for key, value in data.items():
                kid_node = self.construct_tree_from_dict(value, key)
                node.addkid(kid_node)
        elif isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                for item in data:
                    kid_node = self.construct_tree_from_dict(
                        item,
                        "<subtree>",
                    )
                    node.addkid(kid_node)
            else:
                for item in data:
                    node.addkid(Node(f"<leaf>{item}"))
        else:
            raise Exception(data, node_name)
        return node

    def cal_acc(self, pred: dict, answer: dict):
        """
        Calculate normalized tree edit distance(nTED) based accuracy.
        1) Construct tree from dict,
        2) Get tree distance with insert/remove/update cost,
        3) Divide distance with GT tree size (i.e., nTED),
        4) Calculate nTED based accuracy. (= max(1 - nTED, 0 ).
        """
        pred = self.construct_tree_from_dict(self.normalize_dict(pred))
        answer = self.construct_tree_from_dict(self.normalize_dict(answer))
        return max(
            0,
            1
            - (
                zss.distance(
                    pred,
                    answer,
                    get_children=zss.Node.get_children,
                    insert_cost=self.insert_and_remove_cost,
                    remove_cost=self.insert_and_remove_cost,
                    update_cost=self.update_cost,
                    return_operations=False,
                )
                / zss.distance(
                    self.construct_tree_from_dict(self.normalize_dict({})),
                    answer,
                    get_children=zss.Node.get_children,
                    insert_cost=self.insert_and_remove_cost,
                    remove_cost=self.insert_and_remove_cost,
                    update_cost=self.update_cost,
                    return_operations=False,
                )
            ),
        )

class PushToHubCallback(pl.Callback):
    def __init__(self, save_dir, result_dir):
        super().__init__()
        self.save_dir = save_dir
        self.result_dir = result_dir
    
    # @rank_zero_only
    def _save_model(self, pl_module, dir_path, epoch=None):
        """
        Handles actual saving (executed only on global rank 0).
        """
        if epoch is not None:
            print("\n" + f"Saving model checkpoint at epoch {epoch} → {dir_path}")
        else:
            print("\n" + f"Saving final model → {dir_path}")

        pl_module.processor.save_pretrained(os.path.join(dir_path, 'processor'), 
                                            push_to_hub=False)
        pl_module.model.save_pretrained(os.path.join(dir_path, 'model'), 
                                        push_to_hub=False)
        torch.save(pl_module.model.state_dict(), 
                   os.path.join(dir_path, 'model-states.pth'))
        print("\n" + f"Model saved successfully.")


    def on_train_epoch_end(self, trainer, pl_module):
        """
        Save checkpoint periodically during training.
        """
        if trainer.is_global_zero:
            epoch_dir = os.path.join(self.save_dir, f'epoch-{trainer.current_epoch}')
            self._save_model(pl_module, epoch_dir, trainer.current_epoch)
            trainer.strategy.barrier()  # ensure all ranks sync before continuing
        else:
            print("\n" + f"[Rank {trainer.global_rank}] Skipping model save at epoch end.")    
            trainer.strategy.barrier()

    def on_train_end(self, trainer, pl_module):
        """
        Save final model to result_dir at end of training.
        """
        if trainer.is_global_zero:
            print("\n" + "[Rank 0] Saving final model at training end...")
            self._save_model(pl_module, self.result_dir)
            trainer.strategy.barrier()
        else:
            print("\n" + f"[Rank {trainer.global_rank}] Skipping final model save.")    
            trainer.strategy.barrier()

class DebugSaveAndCompareCallback(pl.Callback):
    """
    Debug callback to verify model saving correctness in HPC/DDP settings.
    - Saves model to disk
    - Reloads it
    - Compares key weights
    - Runs sample generation before vs. after save
    """

    def __init__(self, result_dir, sample_batch=None, num_samples=3, compare_keys=None):
        super().__init__()
        self.result_dir = result_dir
        self.sample_batch = sample_batch
        self.num_samples = num_samples
        self.compare_keys = compare_keys or [
            "encoder.encoder.layers.0.self_attn.q_proj.weight",
            "decoder.decoder.embed_tokens.weight",
        ]

    def _checksum(self, tensor):
        return sha1(tensor.cpu().numpy().tobytes()).hexdigest()[:12]

    def _summarize_state_dict(self, state_dict, keys):
        return {k: self._checksum(v) for k, v in state_dict.items() if k in keys}

    def _safe_generate(self, processor, model, sample_batch, num_samples=3):
        model.eval()
        results = []
        for i in range(min(num_samples, len(sample_batch))):
            inputs = processor(sample_batch[i]["image"].convert("RGB"), return_tensors="pt").pixel_values.to(model.device)
            task_prompt = "<s_herbarium>"
            decoder_input_ids = processor.tokenizer(task_prompt, 
                                                    add_special_tokens=False, 
                                                    return_tensors="pt").input_ids
            decoder_input_ids = decoder_input_ids.to(model.device)
            with torch.no_grad():
                output = model.generate(
                    inputs,
                    decoder_input_ids=decoder_input_ids,
                    max_length=model.decoder.config.max_position_embeddings,
                    early_stopping=True,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    use_cache=True,
                    num_beams=1,
                    bad_words_ids=[[processor.tokenizer.unk_token_id]],
                    return_dict_in_generate=True,
                    )
            seq = processor.batch_decode(output.sequences)[0]
            seq = seq.replace(processor.tokenizer.eos_token, 
                              "").replace(processor.tokenizer.pad_token, "")
            results.append(seq)
        return results

    def _run_debug(self, trainer, pl_module):
        """Main debug logic — executed safely at fit end."""
        print("=== Debug Callback: START ===")
        os.makedirs(self.result_dir, exist_ok=True)

        # 1️⃣ Capture before-save checksum
        before_ckpt = self._summarize_state_dict(pl_module.model.state_dict(), self.compare_keys)
        print("Before-save checksums:", before_ckpt)

        # 2️⃣ Run small before-save generation
        if self.sample_batch:
            print("\n🧠 Generating before save:")
            before_texts = self._safe_generate(pl_module.processor, pl_module.model, self.sample_batch, self.num_samples)
            for i, t in enumerate(before_texts):
                print(f"[Before {i}] {t[:200]}")

        # 3️⃣ Save model + processor
        model_dir = os.path.join(self.result_dir, "debug_model")
        processor_dir = os.path.join(self.result_dir, "debug_processor")

        pl_module.model.save_pretrained(model_dir)
        pl_module.processor.save_pretrained(processor_dir)
        torch.save(pl_module.model.state_dict(), os.path.join(self.result_dir, "debug_state.pth"))
        print(f"\n✅ Saved model to {model_dir}")

        # 4️⃣ Reload model
        model2 = VisionEncoderDecoderModel.from_pretrained(model_dir).to(pl_module.model.device)
        processor2 = DonutProcessor.from_pretrained(processor_dir)
        print("Reloaded model successfully.")

        # 5️⃣ Capture after-load checksum
        after_ckpt = self._summarize_state_dict(model2.state_dict(), self.compare_keys)
        print("After-load checksums:", after_ckpt)

        # 6️⃣ Compare checksum differences
        print("\n🔍 Checksum diff:")
        for k in self.compare_keys:
            b, a = before_ckpt.get(k), after_ckpt.get(k)
            status = "MATCH" if b == a else "MISMATCH ❌"
            print(f"{k:<60} {status} ({b} → {a})")

        # 7️⃣ Generate again using reloaded model
        if self.sample_batch:
            print("\n🧠 Generating after reload:")
            after_texts = self._safe_generate(processor2, model2, self.sample_batch, self.num_samples)
            for i, t in enumerate(after_texts):
                print(f"[After {i}] {t[:200]}")

        print("=== Debug Callback: END ===")

    def on_train_epoch_end(self, trainer, pl_module):
        """Safe hook: runs before teardown, on rank 0 only."""
        if not trainer.is_global_zero:
            return
        try:
            self._run_debug(trainer, pl_module)
        except Exception as e:
            import traceback
            print("DEBUG CALLBACK ERROR:", e)
            traceback.print_exc()

def random_example(image_path): 
    dir = os.path.join(image_path, "train")
    image_num = len(os.listdir(dir)) - 1  # exclude metadata.jsonl
    
    # Create a random seed to select a sample
    random_num = random.randint(0, image_num)
    img_name = os.listdir(dir)[random_num]
    img = os.path.join(dir, img_name)
    
    return img

def image_size(image_path):
    img = random_example(image_path)
    img_size = Image.open(img).size
    
    return img_size

def read_config(file):
   filepath = os.path.abspath(f'{file}.yaml')
   with open(filepath, 'r') as stream:
      kwargs = yaml.safe_load(stream)
   return kwargs