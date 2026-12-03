Автоматична розмітка зроблена за допомогою моделі yolov9e.pt.
Інша модель yolov9e.pt навчена на данних для тренування.

Пробував зробити pruning моделі за допомогою бібліотеки torch_pruning але обрізана модель не 
видає передбачення.


| METRIC                              | 0–200 m | 200–400 m |
|-------------------------------------|--------:|----------:|
| Precision                           | 0.3086  | 0.0272    |
| Recall                              | 0.4781  | 0.0690    |
| Time to first detection (seconds)   | 0.0000  | 2.0000    |

[Переглянути відео](runs/video_predictions/eval/eval.mp4)

<video width="640" controls>
  <source src="runs/video_predictions/eval/eval.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>