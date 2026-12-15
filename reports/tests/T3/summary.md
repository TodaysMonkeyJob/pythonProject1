# T3 — конфігурації сенсорів і збої

seed 42, git 79ee6b0e47dc+changes, конфіг c38366fa887e.

## Датчик не встановлено

Політика two_input_table дає ті самі рівні, що absent_L: так, в усіх прогонах.

| Конфігурація | Відносно | Варіант | n | Точність | Пропущені загрози | Хибні тривоги |
| -- | -- | -- | -- | -- | -- | -- |
| повна (камера + газ + мікрофон) | full | non_overestimating/absent_L | 182 | 0.6758 | 1 з 107 | 4 з 75 |
| повна (камера + газ + мікрофон) | full | additive/absent_L | 182 | 0.6758 | 0 з 107 | 5 з 75 |
| повна (камера + газ + мікрофон) | detectable | non_overestimating/absent_L | 182 | 0.6813 | 0 з 106 | 4 з 76 |
| повна (камера + газ + мікрофон) | detectable | additive/absent_L | 182 | 0.6703 | 0 з 106 | 6 з 76 |
| без газу | full | non_overestimating/absent_L | 174 | 0.4828 | 65 з 100 | 0 з 74 |
| без газу | full | additive/absent_L | 174 | 0.4885 | 63 з 100 | 0 з 74 |
| без газу | detectable | non_overestimating/absent_L | 174 | 0.908 | 0 з 35 | 0 з 139 |
| без газу | detectable | additive/absent_L | 174 | 0.8966 | 0 з 35 | 2 з 139 |
| без мікрофона | full | non_overestimating/absent_L | 181 | 0.6077 | 16 з 107 | 4 з 74 |
| без мікрофона | full | additive/absent_L | 181 | 0.6188 | 15 з 107 | 4 з 74 |
| без мікрофона | detectable | non_overestimating/absent_L | 181 | 0.5746 | 0 з 90 | 5 з 91 |
| без мікрофона | detectable | additive/absent_L | 181 | 0.5746 | 0 з 90 | 6 з 91 |
| без камери | full | non_overestimating/absent_L | 181 | 0.5967 | 13 з 107 | 4 з 74 |
| без камери | full | additive/absent_L | 181 | 0.5912 | 13 з 107 | 5 з 74 |
| без камери | detectable | non_overestimating/absent_L | 181 | 0.5691 | 0 з 93 | 5 з 88 |
| без камери | detectable | additive/absent_L | 181 | 0.5635 | 0 з 93 | 6 з 88 |
| лише камера | full | non_overestimating/absent_L | 172 | 0.3488 | 84 з 99 | 0 з 73 |
| лише камера | full | additive/absent_L | 172 | 0.3488 | 84 з 99 | 0 з 73 |
| лише камера | detectable | non_overestimating/absent_L | 172 | 0.9419 | 0 з 15 | 0 з 157 |
| лише камера | detectable | additive/absent_L | 172 | 0.9419 | 0 з 15 | 0 з 157 |
| лише газ | full | non_overestimating/absent_L | 172 | 0.5233 | 28 з 105 | 4 з 67 |
| лише газ | full | additive/absent_L | 172 | 0.5233 | 28 з 105 | 4 з 67 |
| лише газ | detectable | non_overestimating/absent_L | 172 | 0.4535 | 0 з 76 | 5 з 96 |
| лише газ | detectable | additive/absent_L | 172 | 0.4535 | 0 з 76 | 5 з 96 |
| лише мікрофон | full | non_overestimating/absent_L | 172 | 0.4186 | 77 з 99 | 0 з 73 |
| лише мікрофон | full | additive/absent_L | 172 | 0.4186 | 77 з 99 | 0 з 73 |
| лише мікрофон | detectable | non_overestimating/absent_L | 172 | 0.9535 | 0 з 22 | 0 з 150 |
| лише мікрофон | detectable | additive/absent_L | 172 | 0.9535 | 0 з 22 | 0 з 150 |

## Збої

| Сенсор | Збій | Прогонів | Тихих | Виявлено (медіана), с | Перевірки | Варіант | Пропущені загрози | з них видно в коридорі | Хибні HH |
| -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| gas | немає даних | 40 | 0 | 4.8 | sensor_error | non_overestimating/absent_L | 19 з 27 | 0 | 0 |
| gas | немає даних | 40 | 0 | 4.8 | sensor_error | non_overestimating/unknown_corridor | 19 з 27 | 0 | 0 |
| gas | завмерлий показ | 40 | 5 | 61.0 | flat_readings | non_overestimating/absent_L | 15 з 23 | 0 | 0 |
| gas | завмерлий показ | 40 | 5 | 61.0 | flat_readings | non_overestimating/unknown_corridor | 15 з 23 | 0 | 0 |
| gas | постійний нуль | 40 | 36 | 12.4 | noisy | non_overestimating/absent_L | 13 з 31 | 0 | 0 |
| gas | постійний нуль | 40 | 36 | 12.4 | noisy | non_overestimating/unknown_corridor | 13 з 31 | 0 | 0 |
| gas | стрибки | 40 | 2 | 21.2 | noisy,spikes | non_overestimating/absent_L | 0 з 23 | 0 | 15 |
| gas | стрибки | 40 | 2 | 21.2 | noisy,spikes | non_overestimating/unknown_corridor | 0 з 23 | 0 | 15 |
| gas | повільний дрейф | 40 | 40 | None | — | non_overestimating/absent_L | 0 з 24 | 0 | 0 |
| gas | повільний дрейф | 40 | 40 | None | — | non_overestimating/unknown_corridor | 0 з 24 | 0 | 0 |
| gas | сильний шум | 40 | 0 | 14.9 | noisy,spikes | non_overestimating/absent_L | 0 з 24 | 0 | 15 |
| gas | сильний шум | 40 | 0 | 14.9 | noisy,spikes | non_overestimating/unknown_corridor | 0 з 24 | 0 | 15 |
| gas | затримка 20 с | 40 | 40 | None | — | non_overestimating/absent_L | 0 з 26 | 0 | 0 |
| gas | затримка 20 с | 40 | 40 | None | — | non_overestimating/unknown_corridor | 0 з 26 | 0 | 0 |
| gas | застряг на максимумі | 40 | 0 | 18.0 | flat_readings,noisy | non_overestimating/absent_L | 0 з 22 | 0 | 17 |
| gas | застряг на максимумі | 40 | 0 | 18.0 | flat_readings,noisy | non_overestimating/unknown_corridor | 0 з 22 | 0 | 17 |
| camera | немає даних | 40 | 0 | 5.1 | no_frames | non_overestimating/absent_L | 4 з 17 | 0 | 1 |
| camera | немає даних | 40 | 0 | 5.1 | no_frames | non_overestimating/unknown_corridor | 4 з 17 | 4 | 1 |
| camera | завмерлий показ | 40 | 0 | 31.9 | frozen_frame | non_overestimating/absent_L | 2 з 22 | 0 | 1 |
| camera | завмерлий показ | 40 | 0 | 31.9 | frozen_frame | non_overestimating/unknown_corridor | 2 з 22 | 2 | 1 |
| camera | чорний кадр / закритий об'єктив | 40 | 0 | 1.5 | camera_moved,lens_covered | non_overestimating/absent_L | 3 з 20 | 0 | 1 |
| camera | чорний кадр / закритий об'єктив | 40 | 0 | 1.5 | camera_moved,lens_covered | non_overestimating/unknown_corridor | 3 з 20 | 3 | 1 |
| camera | сильний шум | 40 | 40 | None | — | non_overestimating/absent_L | 0 з 22 | 0 | 1 |
| camera | сильний шум | 40 | 40 | None | — | non_overestimating/unknown_corridor | 0 з 22 | 0 | 1 |
| camera | затримка 20 с | 40 | 40 | None | — | non_overestimating/absent_L | 0 з 22 | 0 | 1 |
| camera | затримка 20 с | 40 | 40 | None | — | non_overestimating/unknown_corridor | 0 з 22 | 0 | 1 |
| mic | немає даних | 40 | 0 | 10.0 | no_signal | non_overestimating/absent_L | 3 з 22 | 0 | 0 |
| mic | немає даних | 40 | 0 | 10.0 | no_signal | non_overestimating/unknown_corridor | 3 з 22 | 3 | 0 |
| mic | тиша | 40 | 0 | 13.3 | digital_silence | non_overestimating/absent_L | 6 з 25 | 0 | 0 |
| mic | тиша | 40 | 0 | 13.3 | digital_silence | non_overestimating/unknown_corridor | 6 з 25 | 0 | 0 |
| mic | кліпінг | 40 | 0 | 6.3 | clipping,noisy | non_overestimating/absent_L | 1 з 19 | 0 | 0 |
| mic | кліпінг | 40 | 0 | 6.3 | clipping,noisy | non_overestimating/unknown_corridor | 1 з 19 | 0 | 0 |
| mic | сильний шум | 40 | 0 | 13.6 | noisy | non_overestimating/absent_L | 0 з 25 | 0 | 0 |
| mic | сильний шум | 40 | 0 | 13.6 | noisy | non_overestimating/unknown_corridor | 0 з 25 | 0 | 0 |
| mic | затримка 20 с | 40 | 40 | None | — | non_overestimating/absent_L | 0 з 25 | 0 | 1 |
| mic | затримка 20 с | 40 | 40 | None | — | non_overestimating/unknown_corridor | 0 з 25 | 0 | 1 |
| graphene | немає даних | 40 | 0 | 1.1 | sensor_error | non_overestimating/absent_L | 27 з 27 | 0 | 6 |
| graphene | немає даних | 40 | 0 | 1.1 | sensor_error | non_overestimating/unknown_corridor | 27 з 27 | 27 | 6 |
| graphene | завмерлий показ | 40 | 0 | 60.5 | flat_readings | non_overestimating/absent_L | 23 з 29 | 0 | 7 |
| graphene | завмерлий показ | 40 | 0 | 60.5 | flat_readings | non_overestimating/unknown_corridor | 23 з 29 | 23 | 7 |
| graphene | застряг на максимумі | 40 | 0 | 0.8 | flat_readings,out_of_range | non_overestimating/absent_L | 27 з 27 | 0 | 10 |
| graphene | застряг на максимумі | 40 | 0 | 0.8 | flat_readings,out_of_range | non_overestimating/unknown_corridor | 27 з 27 | 27 | 10 |
| graphene | сильний шум | 40 | 0 | 1.5 | out_of_range | non_overestimating/absent_L | 0 з 26 | 0 | 13 |
| graphene | сильний шум | 40 | 0 | 1.5 | out_of_range | non_overestimating/unknown_corridor | 0 з 26 | 0 | 13 |

Перевірки самодіагностики на справних сенсорах (ті самі сценарії без збою):

* gas: 113 з 480 прогонів мали хоч одну перевірку, що не пройшла
* camera: 0 з 200 прогонів мали хоч одну перевірку, що не пройшла
* mic: 0 з 200 прогонів мали хоч одну перевірку, що не пройшла
