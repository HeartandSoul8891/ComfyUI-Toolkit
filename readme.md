# ComfyUI-Toolkit

This set of tools consits of various tiny helper nodes:

- custom clip text encoder
- custom latent node
- janus pro
- llama prompt enricher
- res multistep node
- text preview

## How to install

* Navigate to `ComfyUI/custom_nodes` in your terminal (cmd).
* Clone the repository under the `custom_nodes` directory using the following command:
  ```
  git clone https://github.com/HeartandSoul8891/ComfyUI-Toolkit comfyui-toolkit
  cd comfyui-toolkit
  ```
* Install dependencies in your Python environment.
    * For Windows Portable, run the following command inside `ComfyUI\custom_nodes\comfyui-toolkit`:
        ```
        ..\..\..\python_embeded\python.exe -m pip install -r requirements.txt
        ```
    * If using venv or conda, activate your Python environment first, then run:
        ```
        pip install -r requirements.txt
        ```
  * For the Janus Pro models
        Make a new folder "Janus Pro" 'under ComfyUI/models'
        
        Clone the entire repo:
            1B model:       git clone https://huggingface.co/deepseek-ai/Janus-Pro-1B
            7B model:       git clone https://huggingface.co/deepseek-ai/Janus-Pro-7B


## custom clip text encoder

This custom node will load wildcards from the wildcards folder in the root of the project. It contains a optional field to set a seperate wildcards location. The "resolved_text" exit point can be connected to a text preview node or further down to a prompt enricher node.

## custom latent node

This custom node offers the following features:

diffusion_version: SD1.5 | SDXL | Z-Image | Qwen-Image | MOSS-Image |SD3 | Flux
this creates the optimal latent with the correct channels for each type of diffusion model.

resolution: 
large choice of efficient and logical resolutions to prevent breaking or cutting of the latent.

batch_size:
the regular batch size as know in other nodes.

a custom_with and custom_height can still be defined.

## Janus Pro

This is a fully rewritten implmentation of the older Janus-pro nodes (wich have been buggy since recent ComfyUI updates).

Janus Pro Loader:
This has been improved to fully suport bfloat16, float16 and float32 precision.

Janus Pro Understand:
Has been improved to have a more precise setting of the "temperature | top_p and max_tokens".
In adittion there's not only a question to be asked to the Janus LLM but also a system prompt to define the AI-agent.

Janus Pro Generate:

This node has ben improved and the top_p setting wich was redundant has been removed, same as the "processor" input

## llama prompt enricher

This node offers a direct connection between ComfyUI and a running llama-cpp installation.

The "conditioning" input can be connected to the "conditioning" output node of the clip text encoder node. This way one can build a prompt of multipe wildcards and let an LLM model build a well written prompt with guidelines you provide. This input can also be seen in the "populated_text" field.

The default location of the LLama backend runs generally "default url:http://127.0.0.1:8000" (can be changed in the node).

The model text field shows the loaded LLM model as reported by LLama-cpp.

The "system_instruction" field is the prompt that is being pushed to the llama-cpp backend and to your LLM model as it initial instruction to handle the prompt. The feedback is channeled to the "conditioning" output wich goes to the Ksampler. An "enriched_prompt" output can be usedto connect  to a text preview node to see the final prompt wich is sent to the Ksampler.

## res multistep node

A simple node that offers the RES_multistep sampler for corellation with the "SamplerCustomAdvanced" node (ksampler).

For Z-Image RES_multistep works well with the "simple" or "beta" scheduler.

Unlike ER-SDE,⁤ there's no eta/s_noise to play with — no noise is injected mid-sampling,︎ so seed + sigmas fully determine the result.︇

## text preview

A basic text preview node, can be used with the clip text encoder or llama prompt enricher