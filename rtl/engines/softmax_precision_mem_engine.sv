// Stable signed INT16 softmax, Q14 probability output. Up to 64 keys.
// Independent rows; optional visible prefix increments each row for prefill.
`timescale 1ns/1ps
module softmax_precision_mem_engine #(parameter DATA_WIDTH=8)(
    input logic clk,rst_n,start,
    input logic [15:0] rows,cols,src_addr,dst_addr,visible_prefix,
    input logic signed [7:0] frac,
    input logic causal,
    output logic busy,done,
    output logic [15:0] rd_addr,wr_addr,
    input logic [DATA_WIDTH-1:0] rd_data,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic rd_en,wr_en
);
    typedef enum logic [3:0] {IDLE,READ_LO,GET_LO,READ_HI,GET_HI,MAX_UPDATE,
        EXP_ADDR,EXP_LUT,EXP_ACC,OUT_PREP,DIV_STEP,ROUND_OUT,WRITE_LO,WRITE_HI,COMPLETE} state_t;
    state_t state;
    logic [15:0] remaining,a_base,y_base;
    logic [6:0] width,visible,index;
    logic causal_hold,exp_pass;
    logic signed [7:0] frac_hold,delta_shift;
    logic signed [15:0] score,max_score;
    logic [16:0] delta;
    logic [47:0] q8;
    logic [49:0] samples;
    logic [29:0] weighted;
    logic [24:0] exp_value;
    logic [24:0] exp_bank[0:63];
    logic [30:0] sum;
    logic [39:0] dividend;
    logic [31:0] rem,rem_next,den;
    logic [15:0] quotient,result;
    logic [5:0] step;
    logic bit_out;
    logic [31:0] total_bytes,a_end,y_end;
    function automatic [47:0] rne(input [47:0] val,input [7:0] sh);
        logic [47:0] q,half;
        begin
            if(sh==0) rne=val;
            else if(sh>=48) rne=0;
            else begin q=val>>sh;half=48'd1<<(sh-1'b1);
                rne=q+48'((|(val&half)) && ((|(val&(half-1'b1)))||q[0]));
            end
        end
    endfunction
    function automatic [49:0] exp_pair(input [7:0] i);
        case(i)
            8'd0: exp_pair={25'd16777216,25'd15760736};
            8'd1: exp_pair={25'd15760736,25'd14805841};
            8'd2: exp_pair={25'd14805841,25'd13908801};
            8'd3: exp_pair={25'd13908801,25'd13066109};
            8'd4: exp_pair={25'd13066109,25'd12274473};
            8'd5: exp_pair={25'd12274473,25'd11530801};
            8'd6: exp_pair={25'd11530801,25'd10832185};
            8'd7: exp_pair={25'd10832185,25'd10175896};
            8'd8: exp_pair={25'd10175896,25'd9559370};
            8'd9: exp_pair={25'd9559370,25'd8980197};
            8'd10: exp_pair={25'd8980197,25'd8436114};
            8'd11: exp_pair={25'd8436114,25'd7924996};
            8'd12: exp_pair={25'd7924996,25'd7444844};
            8'd13: exp_pair={25'd7444844,25'd6993784};
            8'd14: exp_pair={25'd6993784,25'd6570052};
            8'd15: exp_pair={25'd6570052,25'd6171993};
            8'd16: exp_pair={25'd6171993,25'd5798051};
            8'd17: exp_pair={25'd5798051,25'd5446765};
            8'd18: exp_pair={25'd5446765,25'd5116762};
            8'd19: exp_pair={25'd5116762,25'd4806753};
            8'd20: exp_pair={25'd4806753,25'd4515526};
            8'd21: exp_pair={25'd4515526,25'd4241945};
            8'd22: exp_pair={25'd4241945,25'd3984938};
            8'd23: exp_pair={25'd3984938,25'd3743503};
            8'd24: exp_pair={25'd3743503,25'd3516696};
            8'd25: exp_pair={25'd3516696,25'd3303630};
            8'd26: exp_pair={25'd3303630,25'd3103473};
            8'd27: exp_pair={25'd3103473,25'd2915443};
            8'd28: exp_pair={25'd2915443,25'd2738805};
            8'd29: exp_pair={25'd2738805,25'd2572869};
            8'd30: exp_pair={25'd2572869,25'd2416987};
            8'd31: exp_pair={25'd2416987,25'd2270549};
            8'd32: exp_pair={25'd2270549,25'd2132984};
            8'd33: exp_pair={25'd2132984,25'd2003753};
            8'd34: exp_pair={25'd2003753,25'd1882351};
            8'd35: exp_pair={25'd1882351,25'd1768306};
            8'd36: exp_pair={25'd1768306,25'd1661169};
            8'd37: exp_pair={25'd1661169,25'd1560524};
            8'd38: exp_pair={25'd1560524,25'd1465977};
            8'd39: exp_pair={25'd1465977,25'd1377158};
            8'd40: exp_pair={25'd1377158,25'd1293720};
            8'd41: exp_pair={25'd1293720,25'd1215337};
            8'd42: exp_pair={25'd1215337,25'd1141704};
            8'd43: exp_pair={25'd1141704,25'd1072532};
            8'd44: exp_pair={25'd1072532,25'd1007550};
            8'd45: exp_pair={25'd1007550,25'd946506};
            8'd46: exp_pair={25'd946506,25'd889160};
            8'd47: exp_pair={25'd889160,25'd835288};
            8'd48: exp_pair={25'd835288,25'd784681};
            8'd49: exp_pair={25'd784681,25'd737139};
            8'd50: exp_pair={25'd737139,25'd692478};
            8'd51: exp_pair={25'd692478,25'd650523};
            8'd52: exp_pair={25'd650523,25'd611110};
            8'd53: exp_pair={25'd611110,25'd574085};
            8'd54: exp_pair={25'd574085,25'd539303};
            8'd55: exp_pair={25'd539303,25'd506628};
            8'd56: exp_pair={25'd506628,25'd475933};
            8'd57: exp_pair={25'd475933,25'd447098};
            8'd58: exp_pair={25'd447098,25'd420009};
            8'd59: exp_pair={25'd420009,25'd394562};
            8'd60: exp_pair={25'd394562,25'd370657};
            8'd61: exp_pair={25'd370657,25'd348200};
            8'd62: exp_pair={25'd348200,25'd327104};
            8'd63: exp_pair={25'd327104,25'd307285};
            8'd64: exp_pair={25'd307285,25'd288668};
            8'd65: exp_pair={25'd288668,25'd271178};
            8'd66: exp_pair={25'd271178,25'd254749};
            8'd67: exp_pair={25'd254749,25'd239314};
            8'd68: exp_pair={25'd239314,25'd224815};
            8'd69: exp_pair={25'd224815,25'd211194};
            8'd70: exp_pair={25'd211194,25'd198398};
            8'd71: exp_pair={25'd198398,25'd186378};
            8'd72: exp_pair={25'd186378,25'd175086};
            8'd73: exp_pair={25'd175086,25'd164478};
            8'd74: exp_pair={25'd164478,25'd154513};
            8'd75: exp_pair={25'd154513,25'd145151};
            8'd76: exp_pair={25'd145151,25'd136357};
            8'd77: exp_pair={25'd136357,25'd128096};
            8'd78: exp_pair={25'd128096,25'd120335};
            8'd79: exp_pair={25'd120335,25'd113044};
            8'd80: exp_pair={25'd113044,25'd106195};
            8'd81: exp_pair={25'd106195,25'd99761};
            8'd82: exp_pair={25'd99761,25'd93717};
            8'd83: exp_pair={25'd93717,25'd88039};
            8'd84: exp_pair={25'd88039,25'd82705};
            8'd85: exp_pair={25'd82705,25'd77694};
            8'd86: exp_pair={25'd77694,25'd72987};
            8'd87: exp_pair={25'd72987,25'd68565};
            8'd88: exp_pair={25'd68565,25'd64411};
            8'd89: exp_pair={25'd64411,25'd60508};
            8'd90: exp_pair={25'd60508,25'd56842};
            8'd91: exp_pair={25'd56842,25'd53398};
            8'd92: exp_pair={25'd53398,25'd50163};
            8'd93: exp_pair={25'd50163,25'd47124};
            8'd94: exp_pair={25'd47124,25'd44269};
            8'd95: exp_pair={25'd44269,25'd41587};
            8'd96: exp_pair={25'd41587,25'd39067};
            8'd97: exp_pair={25'd39067,25'd36700};
            8'd98: exp_pair={25'd36700,25'd34476};
            8'd99: exp_pair={25'd34476,25'd32388};
            8'd100: exp_pair={25'd32388,25'd30425};
            8'd101: exp_pair={25'd30425,25'd28582};
            8'd102: exp_pair={25'd28582,25'd26850};
            8'd103: exp_pair={25'd26850,25'd25224};
            8'd104: exp_pair={25'd25224,25'd23695};
            8'd105: exp_pair={25'd23695,25'd22260};
            8'd106: exp_pair={25'd22260,25'd20911};
            8'd107: exp_pair={25'd20911,25'd19644};
            8'd108: exp_pair={25'd19644,25'd18454};
            8'd109: exp_pair={25'd18454,25'd17336};
            8'd110: exp_pair={25'd17336,25'd16286};
            8'd111: exp_pair={25'd16286,25'd15299};
            8'd112: exp_pair={25'd15299,25'd14372};
            8'd113: exp_pair={25'd14372,25'd13501};
            8'd114: exp_pair={25'd13501,25'd12683};
            8'd115: exp_pair={25'd12683,25'd11915};
            8'd116: exp_pair={25'd11915,25'd11193};
            8'd117: exp_pair={25'd11193,25'd10515};
            8'd118: exp_pair={25'd10515,25'd9878};
            8'd119: exp_pair={25'd9878,25'd9279};
            8'd120: exp_pair={25'd9279,25'd8717};
            8'd121: exp_pair={25'd8717,25'd8189};
            8'd122: exp_pair={25'd8189,25'd7693};
            8'd123: exp_pair={25'd7693,25'd7227};
            8'd124: exp_pair={25'd7227,25'd6789};
            8'd125: exp_pair={25'd6789,25'd6378};
            8'd126: exp_pair={25'd6378,25'd5991};
            8'd127: exp_pair={25'd5991,25'd5628};
            8'd128: exp_pair={25'd5628,25'd5287};
            8'd129: exp_pair={25'd5287,25'd4967};
            8'd130: exp_pair={25'd4967,25'd4666};
            8'd131: exp_pair={25'd4666,25'd4383};
            8'd132: exp_pair={25'd4383,25'd4118};
            8'd133: exp_pair={25'd4118,25'd3868};
            8'd134: exp_pair={25'd3868,25'd3634};
            8'd135: exp_pair={25'd3634,25'd3414};
            8'd136: exp_pair={25'd3414,25'd3207};
            8'd137: exp_pair={25'd3207,25'd3013};
            8'd138: exp_pair={25'd3013,25'd2830};
            8'd139: exp_pair={25'd2830,25'd2659};
            8'd140: exp_pair={25'd2659,25'd2497};
            8'd141: exp_pair={25'd2497,25'd2346};
            8'd142: exp_pair={25'd2346,25'd2204};
            8'd143: exp_pair={25'd2204,25'd2070};
            8'd144: exp_pair={25'd2070,25'd1945};
            8'd145: exp_pair={25'd1945,25'd1827};
            8'd146: exp_pair={25'd1827,25'd1716};
            8'd147: exp_pair={25'd1716,25'd1612};
            8'd148: exp_pair={25'd1612,25'd1515};
            8'd149: exp_pair={25'd1515,25'd1423};
            8'd150: exp_pair={25'd1423,25'd1337};
            8'd151: exp_pair={25'd1337,25'd1256};
            8'd152: exp_pair={25'd1256,25'd1180};
            8'd153: exp_pair={25'd1180,25'd1108};
            8'd154: exp_pair={25'd1108,25'd1041};
            8'd155: exp_pair={25'd1041,25'd978};
            8'd156: exp_pair={25'd978,25'd919};
            8'd157: exp_pair={25'd919,25'd863};
            8'd158: exp_pair={25'd863,25'd811};
            8'd159: exp_pair={25'd811,25'd762};
            8'd160: exp_pair={25'd762,25'd716};
            8'd161: exp_pair={25'd716,25'd672};
            8'd162: exp_pair={25'd672,25'd631};
            8'd163: exp_pair={25'd631,25'd593};
            8'd164: exp_pair={25'd593,25'd557};
            8'd165: exp_pair={25'd557,25'd523};
            8'd166: exp_pair={25'd523,25'd492};
            8'd167: exp_pair={25'd492,25'd462};
            8'd168: exp_pair={25'd462,25'd434};
            8'd169: exp_pair={25'd434,25'd408};
            8'd170: exp_pair={25'd408,25'd383};
            8'd171: exp_pair={25'd383,25'd360};
            8'd172: exp_pair={25'd360,25'd338};
            8'd173: exp_pair={25'd338,25'd318};
            8'd174: exp_pair={25'd318,25'd298};
            8'd175: exp_pair={25'd298,25'd280};
            8'd176: exp_pair={25'd280,25'd263};
            8'd177: exp_pair={25'd263,25'd247};
            8'd178: exp_pair={25'd247,25'd232};
            8'd179: exp_pair={25'd232,25'd218};
            8'd180: exp_pair={25'd218,25'd205};
            8'd181: exp_pair={25'd205,25'd193};
            8'd182: exp_pair={25'd193,25'd181};
            8'd183: exp_pair={25'd181,25'd170};
            8'd184: exp_pair={25'd170,25'd160};
            8'd185: exp_pair={25'd160,25'd150};
            8'd186: exp_pair={25'd150,25'd141};
            8'd187: exp_pair={25'd141,25'd132};
            8'd188: exp_pair={25'd132,25'd124};
            8'd189: exp_pair={25'd124,25'd117};
            8'd190: exp_pair={25'd117,25'd110};
            8'd191: exp_pair={25'd110,25'd103};
            8'd192: exp_pair={25'd103,25'd97};
            8'd193: exp_pair={25'd97,25'd91};
            8'd194: exp_pair={25'd91,25'd85};
            8'd195: exp_pair={25'd85,25'd80};
            8'd196: exp_pair={25'd80,25'd75};
            8'd197: exp_pair={25'd75,25'd71};
            8'd198: exp_pair={25'd71,25'd67};
            8'd199: exp_pair={25'd67,25'd63};
            8'd200: exp_pair={25'd63,25'd59};
            8'd201: exp_pair={25'd59,25'd55};
            8'd202: exp_pair={25'd55,25'd52};
            8'd203: exp_pair={25'd52,25'd49};
            8'd204: exp_pair={25'd49,25'd46};
            8'd205: exp_pair={25'd46,25'd43};
            8'd206: exp_pair={25'd43,25'd40};
            8'd207: exp_pair={25'd40,25'd38};
            8'd208: exp_pair={25'd38,25'd36};
            8'd209: exp_pair={25'd36,25'd33};
            8'd210: exp_pair={25'd33,25'd31};
            8'd211: exp_pair={25'd31,25'd30};
            8'd212: exp_pair={25'd30,25'd28};
            8'd213: exp_pair={25'd28,25'd26};
            8'd214: exp_pair={25'd26,25'd24};
            8'd215: exp_pair={25'd24,25'd23};
            8'd216: exp_pair={25'd23,25'd22};
            8'd217: exp_pair={25'd22,25'd20};
            8'd218: exp_pair={25'd20,25'd19};
            8'd219: exp_pair={25'd19,25'd18};
            8'd220: exp_pair={25'd18,25'd17};
            8'd221: exp_pair={25'd17,25'd16};
            8'd222: exp_pair={25'd16,25'd15};
            8'd223: exp_pair={25'd15,25'd14};
            8'd224: exp_pair={25'd14,25'd13};
            8'd225: exp_pair={25'd13,25'd12};
            8'd226: exp_pair={25'd12,25'd12};
            8'd227: exp_pair={25'd12,25'd11};
            8'd228: exp_pair={25'd11,25'd10};
            8'd229: exp_pair={25'd10,25'd10};
            8'd230: exp_pair={25'd10,25'd9};
            8'd231: exp_pair={25'd9,25'd8};
            8'd232: exp_pair={25'd8,25'd8};
            8'd233: exp_pair={25'd8,25'd7};
            8'd234: exp_pair={25'd7,25'd7};
            8'd235: exp_pair={25'd7,25'd7};
            8'd236: exp_pair={25'd7,25'd6};
            8'd237: exp_pair={25'd6,25'd6};
            8'd238: exp_pair={25'd6,25'd5};
            8'd239: exp_pair={25'd5,25'd5};
            8'd240: exp_pair={25'd5,25'd5};
            8'd241: exp_pair={25'd5,25'd5};
            8'd242: exp_pair={25'd5,25'd4};
            8'd243: exp_pair={25'd4,25'd4};
            8'd244: exp_pair={25'd4,25'd4};
            8'd245: exp_pair={25'd4,25'd4};
            8'd246: exp_pair={25'd4,25'd3};
            8'd247: exp_pair={25'd3,25'd3};
            8'd248: exp_pair={25'd3,25'd3};
            8'd249: exp_pair={25'd3,25'd3};
            8'd250: exp_pair={25'd3,25'd3};
            8'd251: exp_pair={25'd3,25'd2};
            8'd252: exp_pair={25'd2,25'd2};
            8'd253: exp_pair={25'd2,25'd2};
            8'd254: exp_pair={25'd2,25'd2};
            8'd255: exp_pair={25'd2,25'd2};
            default: exp_pair='0;
        endcase
    endfunction
    assign busy=state!=IDLE;assign done=state==COMPLETE;
    assign rd_addr=a_base+(16'(index)<<1)+16'(state==READ_HI);
    assign rd_en=state==READ_LO||state==READ_HI;
    assign wr_addr=y_base+(16'(index)<<1)+16'(state==WRITE_HI);
    assign wr_en=state==WRITE_LO||state==WRITE_HI;
    assign wr_data=state==WRITE_HI ? DATA_WIDTH'(result[15:8]) : DATA_WIDTH'(result[7:0]);
    assign delta=$unsigned($signed({max_score[15],max_score})-$signed({score[15],score}));
    assign delta_shift=8'sd8-frac_hold;
    assign weighted=30'(samples[49:25])*30'(5'd16-{1'b0,q8[3:0]})+
                    30'(samples[24:0])*30'(q8[3:0]);
    assign exp_value=q8>=48'd4096 ? 25'd0 : 25'(rne(48'(weighted),8'd4));
    assign den={1'b0,sum};
    assign rem_next=(rem<<1)|32'(dividend[39]);
    assign bit_out=rem_next>=den;
    assign total_bytes=32'(rows)*32'(cols)*2;
    assign a_end=32'(src_addr)+total_bytes;assign y_end=32'(dst_addr)+total_bytes;
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE;remaining<='0;a_base<='0;y_base<='0;width<='0;visible<='0;index<='0;
            causal_hold<=0;exp_pass<=0;frac_hold<='0;score<='0;max_score<=-16'sd32768;
            q8<='0;samples<='0;sum<='0;dividend<='0;rem<='0;quotient<='0;result<='0;step<='0;
        end else case(state)
            IDLE:if(start) begin
                remaining<=rows;a_base<=src_addr;y_base<=dst_addr;width<=7'(cols);
                visible<=visible_prefix==0 ? 7'(cols) : 7'(visible_prefix);
                causal_hold<=causal;frac_hold<=frac;index<=0;exp_pass<=0;sum<=0;max_score<=-16'sd32768;
                state<=rows!=0&&cols!=0&&cols<=64&&visible_prefix<=cols&&frac>=-16&&frac<=16&&
                    a_end<=65536&&y_end<=65536&&(src_addr==dst_addr||a_end<=32'(dst_addr)||y_end<=32'(src_addr)) ? READ_LO:COMPLETE;
            end
            READ_LO:state<=GET_LO;
            GET_LO:begin score[7:0]<=rd_data;state<=READ_HI;end
            READ_HI:state<=GET_HI;
            GET_HI:begin score[15:8]<=rd_data;state<=exp_pass ? EXP_ADDR:MAX_UPDATE;end
            MAX_UPDATE:begin
                if(score>max_score)max_score<=score;
                if(index==visible-1'b1)begin index<=0;exp_pass<=1;state<=READ_LO;end
                else begin index<=index+1'b1;state<=READ_LO;end
            end
            EXP_ADDR:begin
                q8<=delta_shift>=0 ? 48'(delta)<<$unsigned(delta_shift) : rne(48'(delta),$unsigned(-delta_shift));
                state<=EXP_LUT;
            end
            EXP_LUT:begin samples<=exp_pair(q8[11:4]);state<=EXP_ACC;end
            EXP_ACC:begin
                exp_bank[index[5:0]]<=exp_value;sum<=sum+31'(exp_value);
                if(index==visible-1'b1)begin index<=0;state<=OUT_PREP;end
                else begin index<=index+1'b1;state<=READ_LO;end
            end
            OUT_PREP:begin
                if(index>=visible)begin result<=0;state<=WRITE_LO;end
                else begin dividend<=40'(exp_bank[index[5:0]])<<14;rem<=0;quotient<=0;step<=0;state<=DIV_STEP;end
            end
            DIV_STEP:begin
                dividend<=dividend<<1;rem<=bit_out ? rem_next-den:rem_next;
                quotient<={quotient[14:0],bit_out};
                if(step==39)state<=ROUND_OUT;else step<=step+1'b1;
            end
            ROUND_OUT:begin result<=quotient+16'(((rem<<1)>den)||(((rem<<1)==den)&&quotient[0]));state<=WRITE_LO;end
            WRITE_LO:state<=WRITE_HI;
            WRITE_HI:begin
                if(index==width-1'b1)begin
                    if(remaining==1)state<=COMPLETE;
                    else begin
                        remaining<=remaining-1'b1;a_base<=a_base+(16'(width)<<1);y_base<=y_base+(16'(width)<<1);
                        if(causal_hold&&visible<width)visible<=visible+1'b1;
                        index<=0;exp_pass<=0;sum<=0;max_score<=-16'sd32768;state<=READ_LO;
                    end
                end else begin index<=index+1'b1;state<=OUT_PREP;end
            end
            COMPLETE:state<=IDLE;
            default:state<=IDLE;
        endcase
    end
endmodule
