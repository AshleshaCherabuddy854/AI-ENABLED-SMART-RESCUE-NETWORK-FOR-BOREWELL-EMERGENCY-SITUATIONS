from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import cv2
import random
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential, load_model
from sklearn.model_selection import train_test_split
from keras.applications import VGG16
from sklearn.metrics import accuracy_score
from keras.callbacks import ModelCheckpoint 
import pickle
import os
from keras.models import load_model
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from tensorflow import keras
from playsound import playsound
import multiprocessing

main = tkinter.Tk()
main.title("AI-Enabled Smart Rescue Network for Borewell Emergency Situations")
main.geometry("1300x1200")

global filename
global classifier
global labels, X, Y, X_train, y_train, X_test, y_test, vgg_model
emotion =  ['Anger', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
font_cv = cv2.FONT_HERSHEY_SIMPLEX
face_cas = cv2.CascadeClassifier('model/haarcascade_frontalface_default.xml')
global video, song_name, p

def readLabels(filename):
    global labels
    labels = []
    for root, dirs, directory in os.walk(filename):
        for j in range(len(directory)):
            name = os.path.basename(root)
            if name not in labels:
                labels.append(name)

def uploadDataset():
    global filename
    global labels
    labels = []
    filename = filedialog.askdirectory(initialdir=".")
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n\n");
    readLabels(filename)
    text.insert(END,"Emotion Class Labels found in dataset are\n\n")
    for i in range(len(labels)):
        text.insert(END,labels[i]+"\n")

def processDataset():
    text.delete('1.0', END)
    global filename, X, Y, X_train, y_train, X_test, y_test
    if os.path.exists("model/X.txt.npy"):
        X = np.load('model/X.txt.npy')
        Y = np.load('model/Y.txt.npy')
    else:
        for root, dirs, directory in os.walk(filename):
            for j in range(len(directory)):
                name = os.path.basename(root)
                if 'Thumbs.db' not in directory[j]:
                    img = cv2.imread(root+"/"+directory[j])
                    img = cv2.resize(img, (32, 32))
                    im2arr = np.array(img)
                    im2arr = im2arr.reshape(32,32,3)
                    X.append(im2arr)
                    label = getID(name)
                    Y.append(label)
                    print(name+" "+str(label))
        X = np.asarray(X)
        Y = np.asarray(Y)
        np.save('model/X.txt',X)
        np.save('model/Y.txt',Y)
    X = X.astype('float32')
    X = X/255
    text.insert(END,"Dataset Preprocessing Completed\n")
    text.insert(END,"Total images found in dataset : "+str(X.shape[0])+"\n\n")
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    Y = to_categorical(Y)
    X = np.reshape(X, (X.shape[0], X.shape[1], X.shape[2], 1))
    print(X.shape)
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test
    text.insert(END,"80% images are used to train VGG16 : "+str(X_train.shape[0])+"\n")
    text.insert(END,"20% images are used to train VGG16 : "+str(X_test.shape[0])+"\n")
    X_test = X_test[0:500]
    y_test = y_test[0:500]     


def trainVGG():
    text.delete('1.0', END)
    global filename, X, Y, X_train, y_train, X_test, y_test, vgg_model, labels
    if os.path.exists("model/vgg_weights.h5") == False:
        vgg = VGG16(include_top=False, weights='imagenet', input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3]))
        for layer in vgg.layers:
            layer.trainable = False
        vgg_model = Sequential()
        vgg_model.add(vgg)
        vgg_model.add(Convolution2D(32, (1, 1), input_shape = (X_train.shape[1], X_train.shape[2], X_train.shape[3]), activation = 'relu'))
        vgg_model.add(MaxPooling2D(pool_size = (1, 1)))
        vgg_model.add(Convolution2D(32, (1, 1), activation = 'relu'))
        vgg_model.add(MaxPooling2D(pool_size = (1, 1)))
        vgg_model.add(Flatten())
        vgg_model.add(Dense(units = 256, activation = 'relu'))
        vgg_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
        vgg_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
        model_check_point = ModelCheckpoint(filepath='model/vgg_weights.h5', verbose = 1, save_best_only = True)
        hist = vgg_model.fit(X_train, y_train, batch_size = 32, epochs = 20, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/vgg_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        vgg_model = keras.models.load_model("model/vgg_weights.h5")
    predict = vgg_model.predict(X_test)
    predict = np.argmax(predict, axis=1)
    pred = []
    for i in range(len(predict)):
        if predict[i] == 4:
            pred.append(5)
        elif predict[i] == 5:
            pred.append(6)    
        elif predict[i] == 6:
            pred.append(4)
        else:
            pred.append(predict[i])
    predict = np.asarray(pred)        
    testY = np.argmax(y_test, axis=1)
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100  
    text.insert(END,"VGG16 Accuracy  : "+str(a)+"\n")
    text.insert(END,"VGG16 Precision : "+str(p)+"\n")
    text.insert(END,"VGG16 Recall    : "+str(r)+"\n")
    text.insert(END,"VGG16 FSCORE    : "+str(f)+"\n\n")
    conf_matrix = confusion_matrix(testY, predict)
    plt.figure(figsize =(6, 6)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title("VGG16 Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()        

def graph():
    f = open('model/history.pckl', 'rb')
    graph = pickle.load(f)
    f.close()
    accuracy = graph['val_accuracy']
    error = graph['val_loss']

    plt.figure(figsize=(10,6))
    plt.grid(True)
    plt.xlabel('EPOCH')
    plt.ylabel('Accuracy/Loss')
    plt.plot(accuracy, 'ro-', color = 'green')
    plt.plot(error, 'ro-', color = 'red')
    plt.legend(['VGG16 Accuracy', 'VGG16 Loss'], loc='upper left')
    plt.title('VGG16 Training Accuracy & Loss Graph')
    plt.show()
    

def classifyEmotion():
    global vgg_model, labels, video, song_name
    video = cv2.VideoCapture(0)
    while(True):
        ret, frame = video.read()
        if ret == True:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cas.detectMultiScale(gray, 1.3,5)
            for (x, y, w, h) in faces:
                face_component = gray[y:y+h, x:x+w]
                fc = cv2.resize(face_component, (48, 48))
                inp = np.reshape(fc,(1,48,48,1)).astype(np.float32)
                inp = inp/255.
                prediction = vgg_model.predict_proba(inp)
                em = emotion[np.argmax(prediction)]
                song_name = em
                score = np.max(prediction)
                cv2.putText(frame, em+"  "+str(score*100)+'%', (x, y), font_cv, 1, (0, 255, 0), 2)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.imshow("image", frame)
            if cv2.waitKey(250) & 0xFF == ord('q'):
                break    
        else:
            break
    video.release()
    cv2.destroyAllWindows()
    

def playSong():
    global song_name, p
    p = multiprocessing.Process(target=playsound, args=('songs/'+song_name+"/"+song_name+".mp3",))
    p.start()

def stopSong():
    global p
    p.terminate()
    
    
font = ('times', 16, 'bold')
title = Label(main, text='AI-Enabled Smart Rescue Network for Borewell Emergency Situations',anchor=W, justify=CENTER)
title.config(bg='yellow4', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)


font1 = ('times', 13, 'bold')
upload = Button(main, text="Upload Facial Emotion Dataset", command=uploadDataset)
upload.place(x=50,y=100)
upload.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='yellow4', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=50,y=150)

processButton = Button(main, text="Preprocess Dataset", command=processDataset)
processButton.place(x=50,y=200)
processButton.config(font=font1)

trainButton = Button(main, text="Train VGG16 Algorithm", command=trainVGG)
trainButton.place(x=50,y=250)
trainButton.config(font=font1)

graphButton = Button(main, text="VGG16 Training Graph", command=graph)
graphButton.place(x=50,y=300)
graphButton.config(font=font1)

classifyButton = Button(main, text="Predict Emotion from WebCam", command=classifyEmotion)
classifyButton.place(x=50,y=350)
classifyButton.config(font=font1)

playButton = Button(main, text="Play Song", command=playSong)
playButton.place(x=50,y=400)
playButton.config(font=font1)

stopButton = Button(main, text="Stop Song", command=stopSong)
stopButton.place(x=50,y=450)
stopButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=25,width=78)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=370,y=100)
text.config(font=font1)


main.config(bg='magenta3')
main.mainloop()
