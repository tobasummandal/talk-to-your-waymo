# Front-camera images for the nuPlan drives

The nuPlan logs index every camera image, so `nu_0X.csv` lists, for each scene frame (0.1 s apart,
frame 0 = the scene's start including its 2 s history), the front-camera (`CAM_F0`) file closest in
time (within 40 ms). 1,220 frames per drive, 4,880 images in all.

To get them: download nuPlan's **mini camera sensor blobs** (nuplan.org, same free account as the
logs), then run `python collect.py --blobs <sensor_blobs folder> --out nuplan_front --width 960`
and zip `nuplan_front/`. Only the four logs' `CAM_F0` folders are needed; the other seven cameras
and other logs can be skipped or deleted.

In the UI: image `nuplan_front/nu_01/NNNN.jpg` is at (NNNN - 20) x 0.1 s on the drive's clock, since
the first 20 images cover the 2 s history. For example, `0092.jpg` matches `Session.ask(text, at_s=7.2)`.
