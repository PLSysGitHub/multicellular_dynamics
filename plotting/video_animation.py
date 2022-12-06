import matplotlib.pyplot as plt
import matplotlib.animation as animation

def make_video_of_two_simulations(cluster, Timesteps, factor_reduction, params, Data_full, Velocities_full, length, path, bitrate, fps):
    
    Number_of_frames = int(Timesteps/factor_reduction)
    
    fig = plt.figure(figsize = (17,8), dpi = 200)
    ax = fig.add_subplot(121)   
    
    c = 0
    Animation_data1 = Data_full[c,cluster,:,::factor_reduction,:]%length
    Animation_velocity_data1 = Velocities_full[c,cluster,:,::factor_reduction,:]
    Positions = Animation_data1[:,0,:]
    Velocities = Animation_velocity_data1[:,0,:]
    graph1, = ax.plot(Positions[:,0], Positions[:,1], '.', markersize = 20, color = 'black')
    q1 = ax.quiver(Positions[:,0], Positions[:,1], Velocities[:,0], Velocities[:,1], color = 'black', angles = 'xy', scale_units = 'xy', scale = 1.)  
    
    ax.set_xlim(0,length)
    ax.set_ylim(0,length)
    plt.axis('off') 
    ax.set_title('MCF10A cells', fontsize = 30)
    ax.plot([0,0,length,length,0],[0,length,length,0,0], color = 'red')
    
    ax2 = fig.add_subplot(122)   
    
    c = 1
    Animation_data2 = Data_full[c,cluster,:,::factor_reduction,:]%length
    Animation_velocity_data2 = Velocities_full[c,cluster,:,::factor_reduction,:]
    Positions = Animation_data2[:,0,:]
    Velocities = Animation_velocity_data2[:,0,:]
    graph2, = ax2.plot(Positions[:,0], Positions[:,1], '.', markersize = 20, color = 'black')
    q2 = ax2.quiver(Positions[:,0], Positions[:,1], Velocities[:,0], Velocities[:,1], color = 'black', angles = 'xy', scale_units = 'xy', scale = 1.)  
    
    ax2.set_xlim(0,length)
    ax2.set_ylim(0,length)
    plt.axis('off') 
    ax2.set_title('MDA-MB-231 cells', fontsize = 30)
    ax2.plot([0,0,length,length,0],[0,length,length,0,0], color = 'red')
    
    def update_graph(num):
        
        Positions1 = Animation_data1[:,num,:]
        Velocities1 = Animation_velocity_data1[:,num,:]    
        graph1.set_data(Positions1[:,0], Positions1[:,1])
        
        Positions2 = Animation_data2[:,num,:]
        Velocities2 = Animation_velocity_data2[:,num,:]    
        graph2.set_data(Positions2[:,0], Positions2[:,1])
        
        global q1
        q1.remove()
        q1 = ax.quiver(Positions1[:,0], Positions1[:,1], Velocities1[:,0], Velocities1[:,1], color = 'black', angles = 'xy', scale_units = 'xy', scale = 0.5, alpha = 0.3)  
        
        global q2
        q2.remove()
        q2 = ax2.quiver(Positions2[:,0], Positions2[:,1], Velocities2[:,0], Velocities2[:,1], color = 'black', angles = 'xy', scale_units = 'xy', scale = 0.5, alpha = 0.3)
        
        return graph1, graph2, q1, q2
    
    ani = animation.FuncAnimation(fig, update_graph, frames=Number_of_frames-1, interval=30, blit=False, repeat = True);
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata=dict(artist='Me'), bitrate=bitrate)
    ani.save(path+f'{params}.mp4', writer = writer)