import time, math, rclpy, numpy as np, yaml
from PIL import Image
from scipy import ndimage as nd
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
M='/home/nvidia/ros2_ws/src/sar_nav/maps/'
meta=yaml.safe_load(open(M+'map.yaml')); res=meta['resolution']; ox,oy=meta['origin'][:2]
g=np.array(Image.open(M+'map.pgm'))[::-1]; dist=nd.distance_transform_edt(~(g==0))*res
rclpy.init(); n=rclpy.create_node('scanerr'); sc=[]
n.create_subscription(LaserScan,'/scan',lambda m: sc.append(m),qos_profile_sensor_data)
t=time.time()
while len(sc)<15 and time.time()-t<10: rclpy.spin_once(n,timeout_sec=0.1)
A=[]; R=[]
for s in sc:
    a=s.angle_min+np.arange(len(s.ranges))*s.angle_increment; r=np.array(s.ranges); ok=np.isfinite(r)&(r>s.range_min)&(r<s.range_max)
    A.append(a[ok]); R.append(r[ok])
a=np.concatenate(A); r=np.concatenate(R)
# search the best camera pose near the red square (car is on red, facing roughly -y)
def miss(x,y,th):
    X=x+r*np.cos(a+th); Y=y+r*np.sin(a+th); ix=((X-ox)/res).astype(int); iy=((Y-oy)/res).astype(int)
    k=(ix>=0)&(iy>=0)&(ix<g.shape[1])&(iy<g.shape[0]); d=np.full(len(X),9.0); d[k]=dist[iy[k],ix[k]]; return d
best=None
for th in np.radians(np.arange(-120,-59,2)):
    for x in np.arange(2.3,3.15,0.05):
        for y in np.arange(2.9,4.5,0.05):
            v=(miss(x,y,th)<0.1).mean()
            if best is None or v>best[0]: best=(v,x,y,th)
v,x,y,th=best; d=miss(x,y,th)
print('best camera pose on red: (%.2f, %.2f) heading %.0f deg, %.0f%% of points within 10 cm'%(x,y,math.degrees(th),100*v))
for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,8)]:
    m=(r>=lo)&(r<hi)
    if m.sum(): print('  range %d-%d m: %5d pts (%2.0f%% of scan), %3.0f%% within 10 cm, median miss %.2f m'%(lo,hi,m.sum(),100*m.mean(),100*(d[m]<0.1).mean(),np.median(d[m])))
img=np.stack([g]*3,-1).copy()
X=x+r*np.cos(a+th); Y=y+r*np.sin(a+th); ix=((X-ox)/res).astype(int); iy=((Y-oy)/res).astype(int)
k=(ix>=0)&(iy>=0)&(ix<g.shape[1])&(iy<g.shape[0])
col=np.where((r<1)[:,None],[255,0,0],np.where((r<3)[:,None],[0,170,0],[0,90,255]))
img[iy[k],ix[k]]=col[k]
cx,cy=int((x-ox)/res),int((y-oy)/res); img[cy-2:cy+3,cx-2:cx+3]=[255,140,0]
Image.fromarray(img[::-1].astype(np.uint8)).resize((g.shape[1]*3,g.shape[0]*3),Image.NEAREST).save('/tmp/claude-1000/-home-nvidia/49ed5749-f7de-46ff-b00f-d295a10f90c4/scratchpad/scanerr.png')
