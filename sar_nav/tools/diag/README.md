Localization diagnostics (run while robot.launch.py ... mission:=false is up; source the workspace first).
  python3 probe.py          topic rates + one scan's angles/valid beams (/scan, depth, odom, particles)
  python3 align.py          live scan projected on the map at the current TF pose, % of points within 10 cm,
                            best small shift; writes align.png next to the script's output path (edit inside)
  python3 scanerr.py        searches the best pose near the red square and prints scan-vs-map match by range
  python3 rec.py out.csv    records /odom_filtered and /amcl_pose (t,src,x,y,yaw) for offline analysis
  python3 watch.py          live pose + scan-match prints (heavy on CPU: ~70%; do not run while testing for real)
Image output paths inside the scripts point at an old scratch folder: change them before use.
