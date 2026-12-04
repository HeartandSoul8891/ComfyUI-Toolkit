import comfy.samplers


class SamplerRES_Multistep:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("SAMPLER",)
    FUNCTION = "get_sampler"
    CATEGORY = "Toolkit"
    DESCRIPTION = "res_multistep sampler for SamplerCustomAdvanced. No extra options: it's a deterministic multistep ODE solver."

    def get_sampler(self):
        if "res_multistep" not in comfy.samplers.KSampler.SAMPLERS:
            raise RuntimeError("'res_multistep' not found — please update ComfyUI.")
        return (comfy.samplers.sampler_object("res_multistep"),)


class SamplerRES_Multistep_CFGPP:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("SAMPLER",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/custom_sampling/samplers"

    def get_sampler(self):
        return (comfy.samplers.sampler_object("res_multistep_cfg_pp"),)


NODE_CLASS_MAPPINGS = {
    "SamplerRES_Multistep": SamplerRES_Multistep,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SamplerRES_Multistep": "SamplerRES_Multistep",
}

# Only register the CFG++ variant if this ComfyUI build has it
if "res_multistep_cfg_pp" in comfy.samplers.KSampler.SAMPLERS:
    NODE_CLASS_MAPPINGS["SamplerRES_Multistep_CFGPP"] = SamplerRES_Multistep_CFGPP
    NODE_DISPLAY_NAME_MAPPINGS["SamplerRES_Multistep_CFGPP"] = "SamplerRES_Multistep_CFGPP"