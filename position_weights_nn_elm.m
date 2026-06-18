function sw_nn_elm = position_weights_nn_elm(nn_elm)
    sw_nn_elm = [1 nn_elm(1)*nn_elm(2)]; % position of weights and biasses
    sw_nn_elm = [sw_nn_elm; (sw_nn_elm(1,2)+1) (sw_nn_elm(1,2)+nn_elm(2))];
    sw_nn_elm = [sw_nn_elm; (sw_nn_elm(2,2)+1) (sw_nn_elm(2,2)+(nn_elm(2)+1)*nn_elm(3))];
    sw_nn_elm = [sw_nn_elm; (sw_nn_elm(3,2)+1) (sw_nn_elm(3,2)+nn_elm(3))];
    sw_nn_elm = [sw_nn_elm; (sw_nn_elm(4,2)+1) (sw_nn_elm(4,2)+nn_elm(3)*nn_elm(4))];
    sw_nn_elm = [sw_nn_elm; (sw_nn_elm(5,2)+1) (sw_nn_elm(5,2)+1)];
end