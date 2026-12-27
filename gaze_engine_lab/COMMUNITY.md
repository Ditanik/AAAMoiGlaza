# GazeMap и gazetrack в лаборатории

`community.ENGINES` содержит ключи `gazemap` и `gazetrack`. Оба адаптера принимают
немирроренный кадр BGR `uint8` и относящиеся к нему координаты MediaPipe в
пикселях. Встроенный в лабораторию вектор `geometry` не используется этими
движками. При невалидном наблюдении `infer()` возвращает `None`.

## GazeMap — `gazemap`

Источник: [fammad/GazeMap@d2d23c1](https://github.com/fammad/GazeMap/tree/d2d23c1d590aedd6dbafb67de7c04a7305919f6a),
файлы `gaze_demo.py`, `gaze_model.py`, `results/final/config.json`.
Порт вычисляет PnP и временно сглаживает позу, нормализует оба глаза в
виртуальную камеру MPIIGaze (60×36, 600 мм, 960 px), выравнивает гистограмму,
зеркалит левый глаз и его yaw, усредняет выходы CNN и объединяет векторы глаз
после обратного поворота. Выход — `[pitch, yaw]` в радианах, в координатах
камеры, до персональной экранной калибровки. Экранный демонстрационный режим
GazeMap не портирован.

Нужны PyTorch, SciPy и два локальных пути:

* `GAZEMAP_MODELS_DIR` — каталог с `lopo_p00.pt` … `lopo_p14.pt` из
  [релиза v1.0.0](https://github.com/fammad/GazeMap/releases/tag/v1.0.0)
  (`gazemap_models.zip`, SHA-256 архива
  `be34521f5d121bb26834b7cda9206f064f7a13ba064f0cc54a0695802a7d46f1`).
  Загрузка только в режиме `weights_only=True`. Адаптер читает все найденные
  фолды, как демо; для теста на участнике MPIIGaze нужно явно указать
  `GAZEMAP_FOLD=pNN` с номером именно этого участника.
* `GAZEMAP_FACE_MODEL` — `6 points-based face model.mat` из оформленного
  доступа к [MPIIGaze](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild),
  переменная `model`, форма `(3, 6)`. Координаты не заменены моделью другого лица.

Код — Apache-2.0; веса из релиза — CC BY-NC-SA 4.0, только для
некоммерческого использования. Исходная [оценка](https://github.com/fammad/GazeMap/blob/d2d23c1d590aedd6dbafb67de7c04a7305919f6a/docs/EVALUATION.md):
LOPO, последний фиксированный epoch, 6.03° на глаз / 4.97° для обоих глаз;
9 кадров калибровки с одного дня дали 3.98° на других днях. Усреднённый
ансамбль нельзя использовать для воспроизведения LOPO: другие фолды уже
видели тестового человека. Анонсированные экранные 1.3–1.6° относятся к одному
пользователю в той же сессии, а нормализация при оценке использует известную
камеру и позу из датасета.

## gazetrack — `gazetrack`

Источник: [wx-quevedo/gazetrack@9a261fb](https://github.com/wx-quevedo/gazetrack/tree/9a261fbde931a8a0daf3522e1b4433136451f69a),
`gaze/mediapipe_head.py`, `gaze/eth_xgaze.py`, `mapping/calibrator.py`.
Антропометрическая модель, SQPnP, ETH-XGaze-нормализация лица (224×224,
600 мм, 960 px), ResNet-18 с оригинальной RGB/ImageNet-нормализацией входа и
обратный поворот взгляда. Выход: `[gaze_yaw, gaze_pitch, head_yaw, head_pitch]`
в градусах. Приближённые параметры камеры (фокусное равно ширине кадра) такие
же, как в обоих исходниках. Для лаборатории допускается CPU; CUDA используется
по умолчанию при доступности, `GAZETRACK_DEVICE` задаёт устройство явно.

Нужны совместимые PyTorch и torchvision. `GAZETRACK_WEIGHTS` — путь к
`eth-xgaze_resnet18.pth` из [hysts/pytorch_mpiigaze_demo v0.2.2](https://github.com/hysts/pytorch_mpiigaze_demo/releases/tag/v0.2.2).
Проверяется SHA-256 из pinned-исходника gazetrack, затем только `weights_only=True`.
MIT исходников gazetrack и hysts не означает MIT для чекпойнта:
в релизе hysts отдельная лицензия на файл не указана. Условия исходного
[ETH-XGaze](https://ait.ethz.ch/projects/2020/ETH-XGaze/) проверяются отдельно.
Адаптеры не загружают, не поставляют и не распространяют внешние артефакты.

### Нативная калибровка gazetrack

Работает на NumPy без нейросети, если четыре угловых входа уже вычислены:

```python
calibrator = NATIVE_CALIBRATORS["gazetrack"]()
calibrator.fit(features, targets_px, sample_weight=weights)
xy_px = calibrator.predict(new_features)
```

Одна строка на уникальную мишень (после агрегации фиксации). В оригинале:
25 мишеней 5×5 с отступом 8% и 8 дополнительных мишеней у краёв и углов с
отступом 2.5%; веса 1.0 для внутренних, 1.5 для внешнего кольца и 2.0 для
дополнительных. Передайте их через `sample_weight`; отсутствие весов даёт
равные веса. Порт охватывает численный fit/predict, без сбора мишеней и
сохранения YAML. `fit_combined(grid_features, grid_px, pursuit_features,
pursuit_px, sample_weight=..., pursuit_weight=...)` принимает уже
синхронизированные по лагу данные pursuit в порядке времени.

Квадратичная регрессия имеет 14 термов против 35 у старого варианта с
координатами лица; исходники описывают ошибку на независимой сетке в 22 раза
выше остатка обучения у старого варианта. `alpha` выбирается по LOO или по
пяти непрерывным блокам pursuit (сетка всегда в обучении, усилена ×20,
выбирается также степень 2/3). Для LOO порт пересчитывает стандартизацию
внутри каждого фолда; upstream стандартизирует весь grid перед LOO.
Отношение термов к примерам выше 0.5 выдаёт предупреждение; предсказания без
клампа, чтобы ошибки за границами экрана оставались видны. `cv_error_px` —
ошибка подбора модели, финальное сравнение требует новых мишеней; смежные
кадры не являются независимыми тестами.

Проверки без камеры и весов: из `lab` —
`python -B -m unittest gaze_engine_lab.test_community`.

## Уведомления и лицензии

GazeMap

Copyright 2026 Fuad Mammadov

https://github.com/fammad/GazeMap

This product includes software developed by Fuad Mammadov.
Licensed under the Apache License, Version 2.0 (see below).

The trained model weights distributed in the "models" release are derived
from the MPIIGaze dataset (Zhang, Sugano, Fritz and Bulling, MPI Informatics)
and are provided under CC BY-NC-SA 4.0, for non-commercial use only.

`community.py` адаптирует предобработку и архитектуру GazeMap к внешним
кадрам/landmarks и локальным артефактам; код gazetrack адаптирован к тому же
API, а слой калибровки перенесён с scikit-learn на NumPy.

### MIT — gazetrack

Copyright (c) 2026 Washington X. Quevedo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Apache License — GazeMap

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or agreed to
      in writing, Licensor provides the Work (and each Contributor provides
      its Contributions) on an "AS IS" BASIS, WITHOUT WARRANTIES OR
      CONDITIONS OF ANY KIND, either express or implied, including, without
      limitation, any warranties or conditions of TITLE, NON-INFRINGEMENT,
      MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely
      responsible for determining the appropriateness of using or
      redistributing the Work and assume any risks associated with Your
      exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
