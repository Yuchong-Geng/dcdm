import argparse
import torch
from transformers import CLIPModel, CLIPProcessor, InstructBlipProcessor, InstructBlipForConditionalGeneration
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from multiprocess import set_start_method

model_id = "zer0int/LongCLIP-GmP-ViT-L-14"
clip_model = CLIPModel.from_pretrained(model_id).eval()
clip_processor = CLIPProcessor.from_pretrained(model_id)

blip_model = InstructBlipForConditionalGeneration.from_pretrained("Salesforce/instructblip-vicuna-7b").eval()
blip_processor = InstructBlipProcessor.from_pretrained("Salesforce/instructblip-vicuna-7b")

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="cifar10",
                    choices=["cifar10", "cifar100"])
parser.add_argument("--save_path", type=str, default="data/cifar10_clip_blip2",
                    help="Base directory to save the processed dataset")
args = parser.parse_args()
save_path = args.save_path
dataset = load_dataset(args.dataset)  # Use "test" for test split
if args.dataset == "cifar100":
    dataset = dataset.rename_column("coarse_label", "label")


def preprocess(batch, rank):
    
    global clip_model, clip_processor, blip_model, blip_processor
    
    device = f"cuda:{(rank or 0) % torch.cuda.device_count()}"
    clip_model.to(device)
    blip_model.to(device)

    batch["image"] = batch.pop("img")
    batch["target"] = batch.pop("label")
    image = batch["image"]

    # --- Caption with InstructBlip ---
    with torch.no_grad():
        prompt = "Describe the main concept in the image with a short, factual sentence. State what it is, what broader category it belongs to, and the key visual details visible in the image that help identify it — such as shape, parts, texture, or scene context. Avoid repeating generic definitions or non-visible functions."
        prompt = [prompt] * len(image)
        blip_inputs = blip_processor(
            images=image, text=prompt, return_tensors="pt").to(device)
        gen_ids = blip_model.generate(**blip_inputs,
                                      do_sample=False,
                                      num_beams=4,
                                      max_length=256,
                                      min_length=64,
                                      repetition_penalty=1.5,
                                      length_penalty=1.0,
                                      )
        caption = [blip_processor.batch_decode(
            gen_ids, skip_special_tokens=True)[i].strip() for i in range(gen_ids.shape[0])]
        caption = [c.replace(prompt[0], "").strip() for c in caption]
        for i, cap in enumerate(caption):
            if cap == "":
                fallback_prompt = "What is this object?"
                retry_inputs = blip_processor(images=[image[i]], text=[fallback_prompt], return_tensors="pt").to(device)
                gen_ids = blip_model.generate(**retry_inputs, do_sample=True, top_p=0.9, temperature=1.0)
                fallback_cap = blip_processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                caption[i] = fallback_cap.replace(fallback_prompt, "").strip()
        batch["caption"] = caption

    # --- Embeddings with CLIP ---
    clip_inputs = clip_processor(
        text=caption, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**clip_inputs)
        image_emb = outputs.image_embeds.cpu().numpy()
        text_emb = outputs.text_embeds.cpu().numpy()
        batch["image_embedding"] = image_emb.astype(np.float32).tolist()
        batch["text_embedding"] = text_emb.astype(np.float32).tolist()

    return batch


if __name__ == "__main__":
    set_start_method("spawn")
    hf_dataset = dataset.map(
        preprocess,
        desc=f"Processing {args.dataset}",
        load_from_cache_file=False,
        batched=True,
        batch_size=32,
        with_rank=True,
        num_proc=torch.cuda.device_count(),
    )

    output_dir = save_path
    hf_dataset.save_to_disk(output_dir)
    print(f"Saved processed dataset to {output_dir}")
