## DeepSeek Quantization
1. Mixed Precision Framework
2. Fine-grained quantization
3. Increasing accumulation precision
4. Mantissa over Exponents
5. Online Quantization

* FP8 Training (Section 3.3; page 14)
<p align="center">
  <img src="https://github.com/muarshad01/DeepSeek/blob/main/images/lec26/deepseek-quantization.png" width="600" height="300" />
</p>


| Research Paper |
|---|
| [DeepSeek-V3 - Jan 2025](https://arxiv.org/pdf/2412.19437)||
| [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale - Nov 2022](https://arxiv.org/abs/2208.07339) |
  * Outliers

***

#### Quantization
* [Blog: A Visual Guide to Quantization by Maarten Grootendorst](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)
  
* Quantization aims to reduce the precision of a model's parameter from higher bit-widths (like 32-bit floating point) to lower bit-widths (like 8-bit integers).

***

#### Symmetric Quantization
* ~~FP32 to INT8~~
* ~~0 in FP32 = 0 in INT8~~

* For a group of weights (the whole matrix, one row, or a small block):
  * scale = largest absolute weight in the group $\div$ top, where top is ${(2^{(bits-1)}-1)}$.
  * Stored number $q = round(w \div \text{top})$, a whole number between -top and +top.
  * Weight used by GPU = $q \times \text{scale}$

||   |  |
|---|---|---|
|                 | scale              | $\frac{\text{max}(\lvert x \rvert)}{2^{(\text{bits} - 1)}-1}$ | 
| Quantiztion     | Stored number      | $q = \bigg\lceil \frac{x}{scale} \bigg \rceil$ | 
| Dequantizqation | Weight used by GPU | $q \times scale$ |

* **NOTE**: Range is within ${\pm(2^{(\text{bits}-1)}-1)}$

***

* [TurboQuant: Redefining AI efficiency with extreme compression](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
