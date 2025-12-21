// based on same file.m

/*
% Dehaze using Dark Channel Prior, following the paper of He, Sun and Tang (CVPR
    % 2009). The refinement of the raw transmission map is performed according to
    % Guided Image Filtering by He, Sun and Tang (ECCV 2010), in order to gain
    % speed.
    [I_dark, I_eroded] = get_dark_channel(I, neighborhood_size_dark_channel);
    
    % L = estimate_atmospheric_light_dcp(I_dark, I);      % original method
    L = estimate_atmospheric_light_rf(I_dark, I);       % refined method
    
    t_initial = transmission_initial(I_eroded, L);
    t = transmission_guided_filtering(t_initial, I,...
        window_size_guided_filter, epsilon);
    t = clip_to_unit_range(t);
    R = inverse_haze_linear(I, t, L, t_thresh);
    R = clip_to_unit_range(R);
*/

// need to decide how to run this
//i.e. import and run the function within this file?
// will have to refactor the getDarkChannel code from main into a function
